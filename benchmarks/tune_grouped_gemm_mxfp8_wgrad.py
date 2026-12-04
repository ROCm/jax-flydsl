#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 The jax-flydsl Authors.
"""Autotuner for the MXFP8 grouped wgrad (dW) kernel.

The NT autotuner does not cover this kernel. Every shape otherwise compiles
the hardcoded 256x256 tile. Sweep the tiles the builder accepts and write the
fastest per (OUT_M, OUT_N, G) to jax_flydsl/kernels/grouped_gemm/grouped_gemm_mxfp8_wgrad_tuned.json.

The contraction is the col-padded tokens per expert. DeepSeek EP=8 puts 32
experts on a GPU and about 48 live tokens on each, which the col quantizer
pads to 128, so the default contraction is 128.

Usage:
    python -m benchmarks.tune_grouped_gemm_mxfp8_wgrad
    python -m benchmarks.tune_grouped_gemm_mxfp8_wgrad --shape 4096,2048,32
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

BLOCK_K = 128

# BLOCK_N must be a multiple of 256. 512-wide tiles abort LLVM during isel
# (BUFFER_LOAD v8i32), so the sweep stays on the tiles that compile.
BLOCK_M_RANGE = (128, 256)
BLOCK_N_RANGE = (256,)
GROUP_M_RANGE = (1, 4, 8, 16)
NUM_XCD_RANGE = (1, 2, 4, 8)
GROUP_N_RANGE = (0,)

# DeepSeek-V4 local experts at EP=8. Gate/up dW is [K, I], down dW is [I, K].
DEEPSEEK_SHAPES = (
    (4096, 2048, 32, "gate_up"),
    (2048, 4096, 32, "down"),
)


def _candidate_grid():
    grid = itertools.product(
        BLOCK_M_RANGE, BLOCK_N_RANGE, GROUP_M_RANGE, NUM_XCD_RANGE, GROUP_N_RANGE
    )
    return list(grid)


def _make_buffers(out_m, out_n, g, tokens):
    """fp8 operands the wgrad sees: e4m3 activations, e5m2 dout, both col-major."""
    rng = np.random.default_rng(0)
    m = g * tokens
    offs = np.arange(0, m + tokens, tokens, dtype=np.int64)
    lhs = jnp.asarray(rng.standard_normal((out_m, m)) * 0.5, jnp.float32).astype(jnp.float8_e4m3fn)
    rhs = jnp.asarray(rng.standard_normal((out_n, m)) * 0.5, jnp.float32).astype(jnp.float8_e5m2)

    def scales(free):
        b = rng.integers(123, 131, size=(free, m // 32)).astype(np.uint8)
        return jax.lax.bitcast_convert_type(jnp.asarray(b).reshape(-1, 4), jnp.int32)

    return lhs, scales(out_m), rhs, scales(out_n), jnp.asarray(offs)


def _bench_one(out_m, out_n, g, tokens, cfg, warmup, rep):
    from jax_flydsl.ops.grouped_gemm_mxfp8 import grouped_gemm_mxfp8_wgrad

    lhs, lhs_scale, rhs, rhs_scale, offs = _make_buffers(out_m, out_n, g, tokens)
    os.environ["FLYDSL_WG_CFG"] = ",".join(str(v) for v in cfg)

    @jax.jit
    def run(lhs, lhs_scale, rhs, rhs_scale, offs):
        return grouped_gemm_mxfp8_wgrad(
            lhs, lhs_scale, rhs, rhs_scale, offs, out_dtype=jnp.float16
        )

    for _ in range(warmup):
        out = run(lhs, lhs_scale, rhs, rhs_scale, offs)
        out.block_until_ready()

    times = []
    for _ in range(rep):
        t0 = time.perf_counter()
        out = run(lhs, lhs_scale, rhs, rhs_scale, offs)
        out.block_until_ready()
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return times[len(times) // 2], out


def _tflops(out_m, out_n, g, tokens, time_ms):
    return (2.0 * out_m * out_n * g * tokens) / (time_ms * 1e-3) / 1e12


def _rel_err(a, b):
    a32, b32 = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return float(np.linalg.norm(a32 - b32) / max(np.linalg.norm(b32), 1e-12))


def tune_shape(out_m, out_n, g, tokens, label, candidates, warmup, rep):
    print(f"\n{'=' * 72}")
    print(f"  {label}: OUT_M={out_m} OUT_N={out_n} G={g} tokens/expert={tokens}")
    print(f"{'=' * 72}", flush=True)

    results = []
    default_out = None
    for cfg in candidates:
        bm, bn, gm, xcd, gn = cfg
        text = f"BM={bm} BN={bn} GM={gm} XCD={xcd} GN={gn}"
        try:
            t, out = _bench_one(out_m, out_n, g, tokens, cfg, warmup, rep)
            tf = _tflops(out_m, out_n, g, tokens, t)
            if cfg == (256, 256, 4, 8, 0):
                default_out = np.asarray(out, np.float32)
            del out
            results.append({"cfg": cfg, "time_ms": t, "tflops": tf})
            print(f"  {text:36s}  {t:8.3f} ms  {tf:7.1f} TFLOPS", flush=True)
        except Exception as e:
            results.append({"cfg": cfg, "time_ms": float("inf"), "error": str(e)[:120]})
            print(f"  {text:36s}  ERROR: {str(e)[:120]}", flush=True)

    valid = [r for r in results if r["time_ms"] != float("inf")]
    if not valid:
        print("  WARNING: all configs failed")
        return None
    winner = min(valid, key=lambda r: r["time_ms"])
    base = next((r for r in valid if r["cfg"] == (256, 256, 4, 8, 0)), None)
    if default_out is not None and winner["cfg"] != (256, 256, 4, 8, 0):
        _, winner_out = _bench_one(out_m, out_n, g, tokens, winner["cfg"], 1, 1)
        err = _rel_err(winner_out, default_out)
        print(f"  winner vs 256x256 rel_err={err:.4f}")
        if err > 0.05:
            print("  REJECTING winner: disagrees with the 256x256 tile")
            return list(base["cfg"]) if base else None
    speedup = (base["time_ms"] / winner["time_ms"]) if base else float("nan")
    bm, bn, gm, xcd, gn = winner["cfg"]
    print(
        f"\n  WINNER: BM={bm} BN={bn} GM={gm} XCD={xcd} GN={gn}  "
        f"({winner['time_ms']:.3f} ms, {winner['tflops']:.1f} TFLOPS, {speedup:.2f}x vs 256x256)"
    )
    return list(winner["cfg"])


def main():
    parser = argparse.ArgumentParser(description="MXFP8 grouped wgrad autotuner")
    parser.add_argument("--shape", type=str, default=None, help="OUT_M,OUT_N,G")
    parser.add_argument("--tokens", type=int, default=128, help="col-padded tokens per expert")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--rep", type=int, default=10)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    if args.tokens % BLOCK_K:
        raise SystemExit(f"--tokens must be a multiple of {BLOCK_K}")
    if args.shape:
        parts = [int(x) for x in args.shape.split(",")]
        shapes = [(parts[0], parts[1], parts[2], "custom")]
    else:
        shapes = DEEPSEEK_SHAPES

    candidates = _candidate_grid()
    print("MXFP8 grouped wgrad autotuner")
    print(f"Device: {jax.devices()}")
    print(f"tokens/expert={args.tokens}  configs={len(candidates)}  warmup={args.warmup} rep={args.rep}")

    all_results = {}
    for out_m, out_n, g, label in shapes:
        cfg = tune_shape(out_m, out_n, g, args.tokens, label, candidates, args.warmup, args.rep)
        if cfg:
            all_results[f"{out_m},{out_n},{g}"] = cfg

    if all_results:
        output_path = args.output or str(Path(__file__).resolve().parent.parent / "jax_flydsl" / "kernels" / "grouped_gemm" / "grouped_gemm_mxfp8_wgrad_tuned.json")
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
