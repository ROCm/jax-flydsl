# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 The jax-flydsl Authors.
"""Grouped GEMM: jax-flydsl (bf16, MXFP8) vs TransformerEngine CK (bf16) vs XLA ragged_dot (fp16).

Times the forward and a full training step (forward + dgrad + wgrad, through
``jax.value_and_grad``) for every MoE expert shape in ``model_shapes.py`` at
several tokens-per-expert, with balanced or imbalanced routing.

Each backend runs in its own precision from the same bf16 inputs, cast and laid
out outside the timed region:

    flydsl_bf16      jax_flydsl.ops.grouped_gemm_bf16                 the reference row
    flydsl_mxfp8     jax_flydsl.ops.grouped_gemm_mxfp8                quantizes inside
    te_ck_bf16       TransformerEngine grouped_dense, CK backend
    ragged_dot_fp16  jax.lax.ragged_dot in fp16, the dtype XLA sends to hipBLASLt's
                     grouped GEMM; in bf16 it takes a far slower path

Every backend's forward is checked against flydsl_bf16 before it is timed. The
step is value_and_grad of <out, dout>, so its time includes that f32 reduction for
every backend alike; bwd = step - fwd.

XLA command buffers are turned off for every row: XLA's fp16 ragged_dot (hipBLASLt
grouped GEMM) breaks HIP graph capture, and they also move the other backends' times.

    python -m benchmarks.bench_grouped_gemm
    python -m benchmarks.bench_grouped_gemm --model qwen3 --tokens-per-expert 512 --routing imbalanced

TE is optional: without ``transformer_engine`` installed its row is skipped. Its CK
grouped GEMM is selected with NVTE_USE_CK_GROUPED_GEMM=1, set below before TE loads.
"""

from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("NVTE_USE_CK_GROUPED_GEMM", "1")
# torch is installed for FlyDSL; without this TE also tries to load its PyTorch extension.
os.environ.setdefault("NVTE_FRAMEWORK", "jax")
_NO_CMD_BUFFER = "--xla_gpu_enable_command_buffer="
if _NO_CMD_BUFFER not in os.environ.get("XLA_FLAGS", "").split():
    os.environ["XLA_FLAGS"] = f"{os.environ.get('XLA_FLAGS', '')} {_NO_CMD_BUFFER}".strip()

import jax_flydsl  # noqa: F401  # before bench_utils starts the backend, so _env sets ROCm paths first
import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.bench_utils import bench_one, compute_tflops
from benchmarks.model_shapes import ALL_MODELS
from jax_flydsl.ops import grouped_gemm_bf16, grouped_gemm_mxfp8

try:
    from transformer_engine.jax.dense import grouped_dense
except ImportError:
    grouped_dense = None

BASE = "flydsl_bf16"
# Forward output vs BASE, relative Frobenius error. MXFP8 rounds to fp8, so it gets more room.
TOL = {"flydsl_mxfp8": 8e-2}
DEFAULT_TOL = 2e-2
# Rows above which a run is skipped, to bound memory on the 256-expert shapes.
MAX_ROWS = 1 << 17


def group_sizes(g: int, tokens_per_expert: int, routing: str, rng) -> np.ndarray:
    total = g * tokens_per_expert
    if routing == "balanced":
        return np.full(g, tokens_per_expert, np.int32)
    # Imbalanced: experts drawn with Zipf-like weights, so a few are hot and some empty.
    w = 1.0 / np.arange(1, g + 1) ** 1.1
    return rng.multinomial(total, rng.permutation(w / w.sum())).astype(np.int32)


def backends(sizes: np.ndarray):
    """name -> (dtype, prepare(w_gnk) -> weight, fwd(x, weight)). Group tables are closed over."""
    gs = jnp.asarray(sizes)
    offs = jnp.asarray(np.concatenate([[0], np.cumsum(sizes)]).astype(np.int32))
    to_gkn = lambda w: jnp.swapaxes(w, 1, 2)
    out = {
        BASE: (jnp.bfloat16, to_gkn, lambda x, w: grouped_gemm_bf16(x, w, offs)),
        "flydsl_mxfp8": (jnp.bfloat16, to_gkn, lambda x, w: grouped_gemm_mxfp8(x, w, offs)),
        "ragged_dot_fp16": (
            jnp.float16,
            to_gkn,
            lambda x, w: jax.lax.ragged_dot(x, w, gs, preferred_element_type=jnp.float16),
        ),
    }
    if grouped_dense is not None:
        out["te_ck_bf16"] = (jnp.bfloat16, to_gkn, lambda x, w: grouped_dense(x, w, gs))
    return out


def frob_rel(a, b) -> float:
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-9))


def run_shape(shape, tpe: int, routing: str, warmup: int, iters: int, rng) -> list[dict]:
    k, g, n = shape.K, shape.G, shape.N
    sizes = group_sizes(g, tpe, routing, rng)
    m = int(sizes.sum())
    # On the device: the 256-expert shapes are gigabytes, too slow to draw on the host.
    kx, kw, kd = jax.random.split(jax.random.key(m + k + n), 3)
    x0 = jax.random.normal(kx, (m, k), jnp.bfloat16) / 8
    w0 = jax.random.normal(kw, (g, n, k), jnp.bfloat16) / 8
    dout = jax.random.normal(kd, (m, n), jnp.bfloat16) / 8
    flops = 2 * m * n * k  # per GEMM; a training step runs three

    rows, ref = [], None
    for name, (dtype, prepare, fwd) in backends(sizes).items():
        x, w = x0.astype(dtype), prepare(w0.astype(dtype))
        f = jax.jit(fwd)
        # Loss = <out, dout>, so the backward sees dout as its cotangent. dout is an argument,
        # not a closure: a captured array becomes a constant baked into the executable.
        step = jax.jit(
            jax.value_and_grad(
                lambda x, w, d, fwd=fwd: jnp.vdot(fwd(x, w).astype(jnp.float32), d.astype(jnp.float32)),
                argnums=(0, 1),
            )
        )
        row = {"shape": shape.label, "K": k, "G": g, "N": n, "M": m, "tpe": tpe,
               "routing": routing, "backend": name}
        try:
            y = f(x, w)
            if name == BASE:
                ref = y
            # No reference when the base row failed; the other rows are still timed.
            row["fwd_err"] = None if ref is None else frob_rel(y, ref)
            fwd_us = bench_one(f, x, w, warmup=warmup, iters=iters)
            step_us = bench_one(step, x, w, dout, warmup=warmup, iters=iters)
        except Exception as e:  # one backend failing must not hide the others
            row["error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:120]}"
            print_row(row, rows)
            rows.append(row)
            continue
        row.update(
            fwd_us=fwd_us,
            step_us=step_us,
            bwd_us=step_us - fwd_us,
            fwd_tflops=compute_tflops(flops, fwd_us),
            step_tflops=compute_tflops(3 * flops, step_us),
        )
        print_row(row, rows)
        rows.append(row)
    print(flush=True)
    return rows


HEADER = (f"{'shape':<16}{'M':>8}{'route':>7} {'backend':<16}{'fwd us':>10}{'TF/s':>7}"
          f"{'step us':>11}{'TF/s':>7}{'bwd us':>10}  {'step vs bf16':>13}  check")


def print_row(r: dict, case: list[dict]) -> None:
    """One result line; ``case`` holds the rows already measured for this shape."""
    head = f"{r['shape']:<16}{r['M']:>8}{r['routing'][:5]:>7} {r['backend']:<16}"
    if "error" in r:
        print(f"{head}  ERROR {r['error']}", flush=True)
        return
    if r["backend"] == BASE:
        base = r["step_us"]
    else:
        base = next((c["step_us"] for c in case if c["backend"] == BASE and "step_us" in c), None)
    rel = f"{r['step_us'] / base:>12.2f}x" if base else f"{'-':>13}"
    tol = TOL.get(r["backend"], DEFAULT_TOL)
    if r["fwd_err"] is None:
        ok = "no reference"
    else:
        ok = "ok" if r["fwd_err"] < tol else f"MISMATCH {r['fwd_err']:.2e}"
    print(
        f"{head}{r['fwd_us']:>10.0f}{r['fwd_tflops']:>7.0f}{r['step_us']:>11.0f}"
        f"{r['step_tflops']:>7.0f}{r['bwd_us']:>10.0f}  {rel}  {ok}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", choices=[*ALL_MODELS, "all"], default="all")
    ap.add_argument("--tokens-per-expert", type=int, nargs="+", default=[128, 512, 2048])
    ap.add_argument("--routing", choices=["balanced", "imbalanced", "both"], default="both")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--json", help="also write all rows to this file")
    args = ap.parse_args()

    models = ALL_MODELS if args.model == "all" else {args.model: ALL_MODELS[args.model]}
    routings = ["balanced", "imbalanced"] if args.routing == "both" else [args.routing]
    rng = np.random.default_rng(0)

    print(f"jax {jax.__version__}  device {jax.devices()[0]}  "
          f"TE: {'CK (NVTE_USE_CK_GROUPED_GEMM=' + os.environ['NVTE_USE_CK_GROUPED_GEMM'] + ')' if grouped_dense else 'not installed'}\n")
    print(HEADER)
    print("-" * len(HEADER), flush=True)
    rows = []
    for shapes in models.values():
        for shape in shapes:
            for tpe in args.tokens_per_expert:
                if shape.G * tpe > MAX_ROWS:
                    continue
                for routing in routings:
                    rows += run_shape(shape, tpe, routing, args.warmup, args.iters, rng)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
