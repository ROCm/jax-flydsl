# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 The jax-flydsl Authors.
"""SiLU inside the MXFP8 grouped GEMM.

The kernel writes silu(gate) * up and keeps the two pre-activations for the
backward. The weight is already packed as [gate_128 | up_128 | ...] and the
forward does not permute it. Checked against two ordinary grouped GEMMs plus
jax.nn.silu. The sigmoid in the kernel is the exp2 + reciprocal form, so the
forward is close rather than bit-identical. The backward applies jax.nn.silu
to the saved halves, and the weight gradient comes back in the packed order.
"""

import pytest

pytest.importorskip("flydsl", reason="requires the FlyDSL compiler wheel")

pytestmark = pytest.mark.integration

import jax
import jax.numpy as jnp
import numpy as np

from jax_flydsl.ops.grouped_gemm_mxfp8 import (
    grouped_gemm_mxfp8_gate_up,
    grouped_gemm_mxfp8_glu,
    pack_glu_columns,
)


def _inputs(dtype, clamp_rows=64):
    g, i, k = 2, 256, 256
    total = g * clamp_rows
    key = jax.random.PRNGKey(0)
    k0, k1, k2 = jax.random.split(key, 3)
    a = (jax.random.normal(k0, (total, k)) * 0.5).astype(dtype)
    w0 = (jax.random.normal(k1, (g, k, i)) * 0.5).astype(dtype)
    w1 = (jax.random.normal(k2, (g, k, i)) * 0.5).astype(dtype)
    offs = jnp.asarray([0, clamp_rows, total], jnp.int32)
    return a, w0, w1, offs


def _silu_up(gate, up, clamp):
    g = gate.astype(jnp.float32)
    u = up.astype(jnp.float32)
    if clamp is not None:
        g = jnp.clip(g, None, clamp)
        u = jnp.clip(u, -clamp, clamp)
    return (jax.nn.silu(g) * u).astype(gate.dtype)


def _reference(a, w0, w1, offs, clamp):
    gate, up = grouped_gemm_mxfp8_gate_up(a, w0, w1, offs)
    return _silu_up(gate, up, clamp)


def _rel(got, want):
    denom = max(float(np.max(np.abs(want))), 1e-6)
    return np.abs(got - want) / denom


@pytest.mark.parametrize("clamp", [None, 1.5])
def test_glu_gemm_matches_two_gemms(clamp):
    a, w0, w1, offs = _inputs(jnp.float16)
    packed = pack_glu_columns(w0, w1)
    got = jax.jit(lambda *xs: grouped_gemm_mxfp8_glu(*xs, clamp_limit=clamp))(a, packed, offs)
    want = jax.jit(lambda *xs: _reference(*xs, clamp))(a, w0, w1, offs)
    rel = _rel(np.asarray(got), np.asarray(want))
    assert rel.max() < 0.08 and rel.mean() < 0.01, f"max {rel.max():.4f} mean {rel.mean():.4f}"


def test_glu_gemm_vjp_matches_reference():
    a, w0, w1, offs = _inputs(jnp.float16)
    packed = pack_glu_columns(w0, w1)
    dout = (jax.random.normal(jax.random.PRNGKey(1), a.shape[:1] + w0.shape[-1:]) * 0.5).astype(a.dtype)

    def fused_grads():
        _, vjp = jax.vjp(lambda x, w: grouped_gemm_mxfp8_glu(x, w, offs, None), a, packed)
        return vjp(dout)

    def ref_grads():
        _, vjp = jax.vjp(lambda x, b0, b1: _reference(x, b0, b1, offs, None), a, w0, w1)
        dx, dw0, dw1 = vjp(dout)
        return dx, pack_glu_columns(dw0, dw1)

    dx, dw = jax.jit(fused_grads)()
    dx_ref, dw_ref = jax.jit(ref_grads)()
    for name, g, w in (("dx", dx, dx_ref), ("dw", dw, dw_ref)):
        rel = _rel(np.asarray(g), np.asarray(w))
        assert rel.max() < 0.08 and rel.mean() < 0.01, f"{name}: max {rel.max():.4f} mean {rel.mean():.4f}"
