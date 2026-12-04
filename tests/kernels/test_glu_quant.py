# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 The jax-flydsl Authors.
"""The fused GLU epilogue must agree with SwiGLU-then-quantize.

The reference is the unfused path: silu(gate) * up in JAX, rounded to the
activation dtype, then the regular dual quantizer. Both round the GLU output to
the activation dtype before quantizing, so they should land on the same fp8
codes almost everywhere; the residual differences come from the kernel's
exp2 + hardware-reciprocal sigmoid against jax.nn.silu.

Agreement is checked after dequantization, relative to the magnitude present,
because MXFP8 carries about two decimal digits and a fixed atol would pass or
fail everything depending on the draw.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_flydsl.ops.glu_mlp import glu_reference, grouped_glu_down_mxfp8
from jax_flydsl.ops.glu_quant import glu_quantize_mxfp8
from jax_flydsl.ops.grouped_gemm_mxfp8 import grouped_gemm_mxfp8
from jax_flydsl.ops.quantize_mxfp8 import dequantize_mxfp8, quantize_mxfp8_grouped

# (G, I, rows_per_expert). The last case is DeepSeek-V4's interdim at EP=8.
SHAPES = [
    (4, 256, 128),
    (8, 512, 256),
    (4, 2048, 384),
]
DTYPES = [jnp.bfloat16, jnp.float16]


def _inputs(g, i, per, dtype, seed=0):
    total_m = g * per
    key = jax.random.PRNGKey(seed)
    # Centred and scaled past 1 so the silu gate sees both signs and a clamp of
    # 1.5 in the clamp case actually bites.
    l1 = ((jax.random.uniform(key, (total_m, 2 * i), dtype=jnp.float32) - 0.5) * 4).astype(dtype)
    offsets = jnp.asarray(np.arange(g + 1, dtype=np.int64) * per)
    return l1, offsets, total_m


def _rel(got, want):
    denom = max(float(np.abs(want).max()), 1e-6)
    return np.abs(got - want) / denom


def test_rejects_unknown_activation():
    """The kernel would run any name but "silu" as GELU, so the op has to refuse it."""
    l1, offsets, total_m = _inputs(4, 256, 128, jnp.bfloat16)
    with pytest.raises(ValueError, match="activation must be one of"):
        glu_quantize_mxfp8(l1, jnp.ones((total_m,), jnp.float32), offsets, activation="relu")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("clamp", [None, 1.5])
@pytest.mark.parametrize("g,i,per", SHAPES)
def test_glu_quant_matches_reference(g, i, per, clamp, dtype):
    l1, offsets, total_m = _inputs(g, i, per, dtype)
    ones = jnp.ones((total_m,), jnp.float32)

    got = jax.jit(lambda a, p, o: glu_quantize_mxfp8(a, p, o, clamp_limit=clamp))(l1, ones, offsets)
    ref = jax.jit(lambda a, o: quantize_mxfp8_grouped(glu_reference(a, clamp), o))(l1, offsets)

    # Rowwise operand, which feeds the forward GEMM.
    rel = _rel(
        np.asarray(dequantize_mxfp8(got["row"], got["row_scale"]))[:total_m, :i],
        np.asarray(dequantize_mxfp8(ref["row"], ref["row_scale"]))[:total_m, :i],
    )
    assert rel.max() < 0.08 and rel.mean() < 0.01, f"row: max {rel.max():.4f} mean {rel.mean():.4f}"

    # Colwise operand, which wgrad reads against the dout quantizer's
    # col_offsets -- so its layout has to be the regular quantizer's exactly.
    # Columns past total_m are pad the quantizer never writes, so only the real ones compare.
    rel = _rel(
        np.asarray(dequantize_mxfp8(got["col"], got["col_scale"]))[:, :total_m],
        np.asarray(dequantize_mxfp8(ref["col"], ref["col_scale"]))[:, :total_m],
    )
    assert rel.max() < 0.08 and rel.mean() < 0.01, f"col: max {rel.max():.4f} mean {rel.mean():.4f}"

    np.testing.assert_array_equal(np.asarray(got["row_offsets"]), np.asarray(ref["row_offsets"]))
    np.testing.assert_array_equal(np.asarray(got["col_offsets"]), np.asarray(ref["col_offsets"]))


def test_glu_quant_applies_probs():
    """Halving the per-row multiplier must halve the dequantized result."""
    l1, offsets, total_m = _inputs(4, 256, 128, jnp.bfloat16, seed=1)
    ones = jnp.ones((total_m,), jnp.float32)
    fn = jax.jit(glu_quantize_mxfp8)
    full = fn(l1, ones, offsets)
    half = fn(l1, ones * 0.5, offsets)

    f = np.asarray(dequantize_mxfp8(full["row"], full["row_scale"]))[:total_m, :256]
    h = np.asarray(dequantize_mxfp8(half["row"], half["row_scale"]))[:total_m, :256]
    assert _rel(h * 2.0, f).max() < 0.02


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("clamp", [None, 1.5])
def test_glu_down_matches_unfused(clamp, dtype):
    """Forward and both gradients against grouped_gemm_mxfp8(glu(l1), b)."""
    g, i, per, n = 4, 512, 256, 512
    l1, offsets, total_m = _inputs(g, i, per, dtype, seed=2)
    b = (jax.random.normal(jax.random.PRNGKey(3), (g, i, n), jnp.float32) * 0.05).astype(dtype)
    dout = jax.random.normal(jax.random.PRNGKey(4), (total_m, n), jnp.float32).astype(dtype)

    def fused(x, w):
        return grouped_glu_down_mxfp8(x, w, offsets, clamp)

    def unfused(x, w):
        return grouped_gemm_mxfp8(glu_reference(x, clamp), w, offsets)

    out_f, vjp_f = jax.vjp(jax.jit(fused), l1, b)
    out_u, vjp_u = jax.vjp(jax.jit(unfused), l1, b)
    dl1_f, db_f = vjp_f(dout)
    dl1_u, db_u = vjp_u(dout)

    for name, got, want in (
        ("out", out_f, out_u),
        ("d_l1", dl1_f, dl1_u),
        ("d_b", db_f, db_u),
    ):
        rel = _rel(np.asarray(got, np.float32), np.asarray(want, np.float32))
        assert rel.max() < 0.05 and rel.mean() < 0.005, (
            f"{name}: max {rel.max():.4f} mean {rel.mean():.4f}"
        )
