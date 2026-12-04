#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 The jax-flydsl Authors.
"""Autotuner for the MXFP8 grouped NT kernel.

For a model's (K, G, N) shapes, sweep a grid of tile-scheduling configs, time
each, and write the fastest per shape to jax_flydsl/kernels/grouped_gemm/grouped_gemm_mxfp8_tuned.json -- the table the
kernel reads at trace time via _load_tuned_cfg. JAX-only; no PyTorch.

Usage:
    python -m benchmarks.tune_grouped_gemm_mxfp8 --model qwen3
    python -m benchmarks.tune_grouped_gemm_mxfp8 --model deepseek-v3 --tokens-per-expert 128
    python -m benchmarks.tune_grouped_gemm_mxfp8 --shape 2048,128,1536
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.model_shapes import ALL_MODELS, MoEShape

# ── Config search space ──────────────────────────────────────────────────────
# A config is (BLOCK_M, GROUP_M, num_xcd, group_n). BLOCK_N is fixed at 256 by
# the kernel. These ranges are hardware/kernel-bounded and model-independent --
# widen an axis here if a tuned winner keeps pegging its boundary.
BLOCK_M_RANGE = (128, 256)
GROUP_M_RANGE = (1, 4, 8, 16, 32, 64, 128)
NUM_XCD_RANGE = (1, 2, 4, 8)
GROUP_N_RANGE = (0,)  # widen to (0, 1, 2) to include N-banding


def _valid(cfg: tuple[int, int, int, int]) -> bool:
    """Drop configs the kernel cannot build or that never help."""
    bm, gm, xcd, gn = cfg
    if bm not in (128, 256):
        return False
    if gm < 1 or xcd not in (1, 2, 4, 8) or gn < 0:
        return False
    return True


def _candidate_grid() -> list[tuple[int, int, int, int]]:
    grid = itertools.product(BLOCK_M_RANGE, GROUP_M_RANGE, NUM_XCD_RANGE, GROUP_N_RANGE)
    return [cfg for cfg in grid if _valid(cfg)]


def _ceildiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _pick_m_pad(G: int, tokens_per_expert: int = 256) -> int:
    """Total benchmark rows = tokens_per_expert * G, clamped to fit one GPU.

    Cap at 32768 rows (~2GB for K=7168 bf16) so large-G shapes (e.g. DeepSeek
    G=256) do not OOM the single-kernel microbenchmark.
    """
    target = G * tokens_per_expert
    target = min(target, 32768)
    target = max(target, 4096)
    return _ceildiv(target, 256) * 256


def _make_buffers(M_pad: int, K: int, G: int, N: int):
    key = jax.random.PRNGKey(42)
    a = jax.random.uniform(key, (M_pad, K), dtype=jnp.bfloat16)
    b = jax.random.uniform(jax.random.split(key)[0], (G, K, N), dtype=jnp.bfloat16)
    tokens_per_expert = M_pad // G
    offsets = np.array([i * tokens_per_expert for i in range(G + 1)], dtype=np.int64)
    group_offsets = jnp.array(offsets, dtype=jnp.int64)
    return a, b, group_offsets


def _bench_one_cfg(
    M_pad: int, K: int, G: int, N: int,
    cfg: tuple[int, int, int, int],
    warmup: int = 3,
    rep: int = 20,
) -> float:
    """Benchmark a single config. Returns median GEMM time in ms.

    Quantization happens once, outside the timed loop -- only the NT launcher
    (scale-preshuffle + MFMA GEMM) is timed, since that is what the config tunes.
    """
    from jax_flydsl.ops.quantize_mxfp8 import quantize_mxfp8_grouped, quantize_mxfp8_weights
    from jax_flydsl.ops.grouped_gemm_mxfp8 import grouped_gemm_mxfp8_nt

    a_bf16, b_bf16, group_offsets = _make_buffers(M_pad, K, G, N)

    q_a = quantize_mxfp8_grouped(a_bf16, group_offsets)
    a_fp8 = q_a["row"]
    a_scale = q_a["row_scale"]
    row_offsets = q_a["row_offsets"]

    b_fp8, b_scale, _, _ = quantize_mxfp8_weights(b_bf16)

    bm, gm, xcd, gn = cfg
    os.environ["FLYDSL_NT_CFG"] = f"{bm},{gm},{xcd},{gn}"  # the op passes no cfg, so this picks it

    @jax.jit
    def run(a_fp8, a_scale, b_fp8, b_scale, offsets):
        return grouped_gemm_mxfp8_nt(a_fp8, a_scale, b_fp8, b_scale, offsets)

    for _ in range(warmup):
        out = run(a_fp8, a_scale, b_fp8, b_scale, row_offsets)
        out.block_until_ready()

    times = []
    for _ in range(rep):
        t0 = time.perf_counter()
        out = run(a_fp8, a_scale, b_fp8, b_scale, row_offsets)
        out.block_until_ready()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)

    times.sort()
    return times[len(times) // 2]


def _tflops(K: int, N: int, M_pad: int, time_ms: float) -> float:
    return (2 * M_pad * N * K) / (time_ms * 1e-3) / 1e12


def tune_shape(shape: MoEShape, candidates, warmup: int, rep: int, tokens_per_expert: int):
    M_pad = _pick_m_pad(shape.G, tokens_per_expert)
    print(f"\n{'='*66}")
    print(f"  {shape.label}: K={shape.K}, G={shape.G}, N={shape.N}, M_pad={M_pad}")
    print(f"{'='*66}")

    results = []
    for cfg in candidates:
        bm, gm, xcd, gn = cfg
        label = f"BM={bm} GM={gm} XCD={xcd} GN={gn}"
        try:
            t = _bench_one_cfg(M_pad, shape.K, shape.G, shape.N, cfg, warmup, rep)
            tf = _tflops(shape.K, shape.N, M_pad, t)
            results.append({"cfg": cfg, "time_ms": t, "tflops": tf})
            print(f"  {label:28s}  {t:8.3f} ms  {tf:7.1f} TFLOPS")
        except Exception as e:  # soft-fail: record inf, keep sweeping
            results.append({"cfg": cfg, "time_ms": float("inf"), "error": str(e)[:80]})
            print(f"  {label:28s}  ERROR: {str(e)[:80]}")

    valid = [r for r in results if r["time_ms"] != float("inf")]
    if not valid:
        print("  WARNING: all configs failed!")
        return None

    winner = min(valid, key=lambda r: r["time_ms"])
    speedup = max(r["time_ms"] for r in valid) / winner["time_ms"]
    bm, gm, xcd, gn = winner["cfg"]
    print(f"\n  WINNER: BM={bm} GM={gm} XCD={xcd} GN={gn}  "
          f"({winner['time_ms']:.3f} ms, {winner['tflops']:.1f} TFLOPS, {speedup:.2f}x vs worst)")
    return list(winner["cfg"])


def main():
    parser = argparse.ArgumentParser(description="MXFP8 grouped NT kernel autotuner")
    parser.add_argument("--model", choices=list(ALL_MODELS.keys()), default="qwen3")
    parser.add_argument("--shape", type=str, default=None, help="Custom shape as 'K,G,N'")
    parser.add_argument("--tokens-per-expert", type=int, default=256,
                        help="Tokens per expert for buffer sizing (default 256)")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--rep", type=int, default=20)
    parser.add_argument("--output", type=str, default=None, help="Output JSON path")
    args = parser.parse_args()

    if args.shape:
        parts = [int(x) for x in args.shape.split(",")]
        assert len(parts) == 3, "--shape must be 'K,G,N'"
        shapes = [MoEShape(K=parts[0], G=parts[1], N=parts[2], label="custom")]
    else:
        shapes = ALL_MODELS[args.model]

    candidates = _candidate_grid()
    print("MXFP8 grouped NT autotuner")
    print(f"Device: {jax.devices()[0]}")
    print(f"Model: {args.model if not args.shape else 'custom'}  "
          f"tokens/expert={args.tokens_per_expert}")
    print(f"Configs: {len(candidates)}  warmup={args.warmup} rep={args.rep}")

    all_results = {}
    for shape in shapes:
        if shape.K < 256 or shape.K % 128 != 0:
            print(f"\n  SKIPPING {shape.label}: K={shape.K} invalid")
            continue
        cfg = tune_shape(shape, candidates, args.warmup, args.rep, args.tokens_per_expert)
        if cfg:
            all_results[f"{shape.K},{shape.G},{shape.N}"] = cfg

    if all_results:
        output_path = args.output or str(Path(__file__).resolve().parent.parent / "jax_flydsl" / "kernels" / "grouped_gemm" / "grouped_gemm_mxfp8_tuned.json")
        existing = {}
        if os.path.exists(output_path):
            with open(output_path) as f:
                existing = json.load(f)
        existing.update(all_results)
        with open(output_path, "w") as f:
            json.dump(existing, f, indent=2)
        print(f"\nWrote {len(all_results)} shape(s) to {output_path}")
        print(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    main()
