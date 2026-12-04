# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 The jax-flydsl Authors.
"""Causal flash attention: jax-flydsl vs plain XLA attention, forward and a training step.

Times ``flash_attn`` against the attention XLA compiles from ``jnp`` ops (scores, causal mask,
f32 softmax, weighted sum; it materializes the [B, H, S, S] scores) for shapes real models run, and
checks the forward against the XLA result before timing it. The step is ``value_and_grad`` of
``<out, dout>``, so it includes the backward.

FLOPs follow the usual flash-attention accounting: forward ``2 * B * Hq * (S^2 / 2) * (Dqk + Dv)``
(causal halves the full square), backward 2.5x that, so a step is 3.5x. TF/s are per phase.

    python -m benchmarks.bench_flash_attn
    python -m benchmarks.bench_flash_attn --shape june_full

Not compared here: sliding-window attention (the ops do not expose it) and any other fused
attention library.
"""

from __future__ import annotations

import argparse
import json

import jax
import jax_flydsl  # noqa: F401  # before bench_utils starts the backend, so _env sets ROCm paths first
import jax.numpy as jnp
import numpy as np

from benchmarks.bench_utils import bench_one, compute_tflops
from jax_flydsl.ops import flash_attn

# name -> (batch, seq, q heads, kv heads, d_qk, d_v)
SHAPES = {
    "june_full": (8, 4096, 20, 5, 128, 128),  # Marin June 67B-A2B full-causal layers
    "llama_gqa": (4, 4096, 32, 8, 128, 128),
    "dsv3_mla": (1, 4096, 128, 128, 192, 128),  # DeepSeek-V3: 128 heads, Q/K 192 wide, V 128
    "dsv3_mla_2k": (2, 2048, 128, 128, 192, 128),
    "long_8k": (1, 8192, 20, 5, 128, 128),
}
TOL = 2e-2  # forward relative Frobenius error against the XLA result


def xla_attention(q, k, v, scale):
    """Causal attention as XLA compiles it from jnp ops: f32 scores and softmax, [B, H, S, S] in memory."""
    b, s, hq, _ = q.shape
    rep = hq // k.shape[2]
    k, v = jnp.repeat(k, rep, axis=2), jnp.repeat(v, rep, axis=2)
    scores = jnp.einsum("bshd,bthd->bhst", q, k, preferred_element_type=jnp.float32) * scale
    mask = jnp.tril(jnp.ones((s, s), bool))
    p = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf), axis=-1).astype(q.dtype)
    return jnp.einsum("bhst,bthd->bshd", p, v)


def frob_rel(a, b) -> float:
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-9))


def run(name, shape, warmup, iters):
    b, s, hq, hkv, dqk, dv = shape
    ks = jax.random.split(jax.random.key(0), 4)
    q = jax.random.normal(ks[0], (b, s, hq, dqk), jnp.bfloat16)
    k = jax.random.normal(ks[1], (b, s, hkv, dqk), jnp.bfloat16)
    v = jax.random.normal(ks[2], (b, s, hkv, dv), jnp.bfloat16)
    dout = jax.random.normal(ks[3], (b, s, hq, dv), jnp.bfloat16)
    scale = 1.0 / np.sqrt(dqk)
    fwd_flops = 2 * b * hq * (s * s / 2) * (dqk + dv)

    backends = {
        "flydsl": lambda q, k, v: flash_attn(q, k, v, scale=scale),
        "xla": lambda q, k, v: xla_attention(q, k, v, scale),
    }
    rows, ref = [], None
    for backend in ("xla", "flydsl"):  # xla first: it is the reference
        fwd = backends[backend]
        f = jax.jit(fwd)
        step = jax.jit(
            jax.value_and_grad(
                lambda q, k, v, d: jnp.vdot(fwd(q, k, v).astype(jnp.float32), d.astype(jnp.float32)), argnums=(0, 1, 2)
            )
        )
        row = {"shape": name, "B": b, "S": s, "Hq": hq, "Hkv": hkv, "Dqk": dqk, "Dv": dv, "backend": backend}
        try:
            y = f(q, k, v)
            if backend == "xla":
                ref = y
            row["fwd_err"] = None if backend == "xla" else frob_rel(y, ref)
            fwd_us = bench_one(f, q, k, v, warmup=warmup, iters=iters)
            step_us = bench_one(step, q, k, v, dout, warmup=warmup, iters=iters)
        except Exception as e:  # e.g. the XLA baseline running out of memory must not hide flydsl
            row["error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:100]}"
            rows.append(row)
            continue
        bwd_us = step_us - fwd_us
        row.update(
            fwd_us=fwd_us, bwd_us=bwd_us, step_us=step_us,
            fwd_tflops=compute_tflops(fwd_flops, fwd_us), bwd_tflops=compute_tflops(2.5 * fwd_flops, bwd_us),
        )
        rows.append(row)
    return rows


HEADER = (f"{'shape':<13}{'B x S':>10} {'heads':>9} {'dqk/dv':>8} {'backend':<8}"
          f"{'fwd ms':>9}{'TF/s':>7}{'bwd ms':>9}{'TF/s':>7}{'step ms':>10}  {'vs xla step':>11}  check")


def print_rows(rows):
    base = next((r.get("step_us") for r in rows if r["backend"] == "xla"), None)
    for r in rows:
        head = (f"{r['shape']:<13}{str(r['B']) + 'x' + str(r['S']):>10} {str(r['Hq']) + '/' + str(r['Hkv']):>9} "
                f"{str(r['Dqk']) + '/' + str(r['Dv']):>8} {r['backend']:<8}")
        if "error" in r:
            print(f"{head}  ERROR {r['error']}", flush=True)
            continue
        rel = f"{base / r['step_us']:>10.2f}x" if base else f"{'-':>11}"
        ok = "reference" if r["fwd_err"] is None else ("ok" if r["fwd_err"] < TOL else f"MISMATCH {r['fwd_err']:.2e}")
        print(f"{head}{r['fwd_us'] / 1000:>9.3f}{r['fwd_tflops']:>7.0f}{r['bwd_us'] / 1000:>9.3f}{r['bwd_tflops']:>7.0f}"
              f"{r['step_us'] / 1000:>10.3f}  {rel}  {ok}", flush=True)
    print(flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shape", choices=[*SHAPES, "all"], default="all")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--json", help="also write all rows to this file")
    args = ap.parse_args()
    names = list(SHAPES) if args.shape == "all" else [args.shape]

    print(f"jax {jax.__version__}  device {jax.devices()[0]}\n")
    print(HEADER)
    print("-" * len(HEADER), flush=True)
    all_rows = []
    for n in names:
        rows = run(n, SHAPES[n], args.warmup, args.iters)
        print_rows(rows)
        all_rows += rows
    if args.json:
        with open(args.json, "w") as f:
            json.dump(all_rows, f, indent=1)


if __name__ == "__main__":
    main()
