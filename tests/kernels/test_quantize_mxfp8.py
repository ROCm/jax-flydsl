# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 The jax-flydsl Authors.
"""Grouped MXFP8 quantization, in both operand orientations."""

import pytest

pytest.importorskip("flydsl", reason="requires the FlyDSL compiler wheel")

# Integration test: builds a FlyDSL kernel (imports flydsl at build time).
pytestmark = pytest.mark.integration

import jax
import jax.numpy as jnp
import numpy as np
from tests._numerics import max_rel_err, offsets_from_sizes

from jax_flydsl.ops.quantize_mxfp8 import (
    COL_PAD,
    ROW_PAD,
    SCALE_BLOCK,
    col_padded_rows,
    dequantize_mxfp8,
    quantize_mxfp8_grouped,
    quantize_mxfp8,
    quantize_mxfp8_weights,
    row_padded_rows,
    scale_bytes,
)

N = 256
SIZES = [100, 60, 200, 40]

# Normalised against the group's peak, so this is the error of an element at
# full scale. E4M3 keeps 3 mantissa bits, and an E8M0 scale is a power of two,
# so a block's peak can land anywhere in the top octave of the fp8 range --
# worst case is about a 2^-3 step, doubled by that placement.
TOL = 0.15


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def _inputs(rng, sizes=SIZES, n=N):
    offs = offsets_from_sizes(sizes)
    x = jnp.asarray(rng.standard_normal((int(sum(sizes)), n)), jnp.bfloat16)
    return x, offs


def test_output_shapes_and_dtypes(rng):
    x, offs = _inputs(rng)
    g, total_m = len(SIZES), x.shape[0]
    out = quantize_mxfp8_grouped(x, offs)

    assert out["row"].shape == (row_padded_rows(total_m, g), N)
    assert out["col"].shape == (N, col_padded_rows(total_m, g))
    assert out["row"].dtype == jnp.float8_e4m3fn
    assert out["col"].dtype == jnp.float8_e4m3fn
    assert out["row_sizes"].shape == (g,)
    assert out["col_sizes"].shape == (g,)
    assert out["row_offsets"].shape == (g + 1,)
    assert out["col_offsets"].shape == (g + 1,)


def test_rowwise_round_trip(rng):
    """The rowwise operand, blocked along N, must reconstruct each group."""
    x, offs = _inputs(rng)
    out = quantize_mxfp8_grouped(x, offs)
    deq = dequantize_mxfp8(out["row"], out["row_scale"])
    ro = np.asarray(out["row_offsets"])
    src_off = np.asarray(offs)

    for g, n_g in enumerate(SIZES):
        src = x[src_off[g] : src_off[g] + n_g]
        got = deq[ro[g] : ro[g] + n_g, :N]
        assert max_rel_err(got, src) < TOL, f"group {g}"


def test_colwise_round_trip(rng):
    """The colwise operand is transposed and blocked along M.

    This is the half that stages a transpose through LDS, so it is where a
    layout bug would show up -- the error would be order-one, not order-1e-2.
    """
    x, offs = _inputs(rng)
    out = quantize_mxfp8_grouped(x, offs)
    deq = dequantize_mxfp8(out["col"], out["col_scale"])
    co = np.asarray(out["col_offsets"])
    src_off = np.asarray(offs)

    for g, n_g in enumerate(SIZES):
        src = x[src_off[g] : src_off[g] + n_g]
        got = deq[:, co[g] : co[g] + n_g].T
        assert max_rel_err(got, src) < TOL, f"group {g}"


def test_orientations_are_independently_blocked(rng):
    """The two orientations are not copies of each other.

    Row blocks run along N and column blocks along M, so an element sits in
    different 32-wide blocks with different scales in each. Both approximate the
    input, but they are not required to agree, and asserting that they do would
    be asserting something false.
    """
    x, offs = _inputs(rng)
    out = quantize_mxfp8_grouped(x, offs)
    row = dequantize_mxfp8(out["row"], out["row_scale"])
    col = dequantize_mxfp8(out["col"], out["col_scale"])
    ro, co = np.asarray(out["row_offsets"]), np.asarray(out["col_offsets"])

    n_g = SIZES[0]
    r = np.asarray(row[ro[0] : ro[0] + n_g, :N], np.float32)
    c = np.asarray(col[:, co[0] : co[0] + n_g].T, np.float32)
    assert not np.array_equal(r, c)
    assert np.abs(r - c).max() < TOL * np.abs(r).max()


def test_padded_offsets_follow_each_granularity(rng):
    """Every group is padded up independently, to 64 rowwise and 128 colwise."""
    x, offs = _inputs(rng)
    out = quantize_mxfp8_grouped(x, offs)
    ro = np.asarray(out["row_offsets"])
    co = np.asarray(out["col_offsets"])

    assert ro[0] == 0 and co[0] == 0
    for g, n_g in enumerate(SIZES):
        assert ro[g + 1] - ro[g] == -(-n_g // ROW_PAD) * ROW_PAD, f"row group {g}"
        assert co[g + 1] - co[g] == -(-n_g // COL_PAD) * COL_PAD, f"col group {g}"
    assert np.array_equal(np.asarray(out["row_sizes"]), np.diff(ro))
    assert np.array_equal(np.asarray(out["col_sizes"]), np.diff(co))


def test_every_group_writes_its_own_rows(rng):
    """Each group's rows round-trip. The pad rows between groups are undefined.

    The kernel writes each group and nothing else, so the gap between one
    group's last real row and the next group's start keeps whatever the
    allocator last left in the output buffer. Asserting that gap is zero
    passes or fails on allocator luck rather than on kernel behaviour, so
    what is checked here is the rows that actually get written. Nothing reads
    the gap: each GEMM is handed the same padded offset table and stays inside
    the groups it describes.
    """
    x, offs = _inputs(rng)
    out = quantize_mxfp8_grouped(x, offs)
    deq = dequantize_mxfp8(out["row"], out["row_scale"])
    ro = np.asarray(out["row_offsets"])
    src = np.asarray(offs)

    for g, n_g in enumerate(SIZES):
        if not n_g:
            continue
        got = deq[ro[g] : ro[g] + n_g, :N]
        want = x[src[g] : src[g] + n_g]
        assert max_rel_err(got, want) < TOL, f"group {g} live rows"


def test_scales_are_valid_e8m0(rng):
    """E8M0 is exponent-only; 0xFF is the NaN code and must not appear."""
    x, offs = _inputs(rng)
    out = quantize_mxfp8_grouped(x, offs)
    sb = np.asarray(scale_bytes(out["row_scale"], out["row"].shape[0], N), np.int32)
    assert sb.shape == (out["row"].shape[0], N // SCALE_BLOCK)
    # Only the groups' own rows are written; the pad rows hold whatever was there before.
    ro = np.asarray(out["row_offsets"])
    live = np.concatenate([sb[ro[g] : ro[g] + n_g] for g, n_g in enumerate(SIZES)])
    assert not (live == 0xFF).any()


def test_e5m2_for_gradients(rng):
    """Gradients quantize to E5M2, which trades mantissa for range."""
    x, offs = _inputs(rng)
    out = quantize_mxfp8_grouped(x, offs, out_dtype=jnp.float8_e5m2)
    assert out["row"].dtype == jnp.float8_e5m2
    assert out["col"].dtype == jnp.float8_e5m2
    deq = dequantize_mxfp8(out["row"], out["row_scale"])
    ro = np.asarray(out["row_offsets"])
    src_off = np.asarray(offs)
    # E5M2 keeps 2 mantissa bits, so it is coarser than the E4M3 tolerance.
    assert max_rel_err(deq[ro[0] : ro[0] + SIZES[0], :N], x[src_off[0] : src_off[0] + SIZES[0]]) < 2 * TOL


def test_empty_group(rng):
    """A group with no tokens still consumes a padded slot."""
    sizes = [128, 0, 64, 32]
    x, offs = _inputs(rng, sizes=sizes)
    out = quantize_mxfp8_grouped(x, offs)
    ro = np.asarray(out["row_offsets"])
    assert ro[2] - ro[1] == 0
    deq = dequantize_mxfp8(out["row"], out["row_scale"])
    src_off = np.asarray(offs)
    assert max_rel_err(deq[ro[0] : ro[0] + sizes[0], :N], x[src_off[0] : src_off[0] + sizes[0]]) < TOL


# --------------------------------------------------------------------------- #
# Dense weights, both orientations
# --------------------------------------------------------------------------- #

W_SHAPE = (4, 128, 192)  # G, K, N -- all different, so a transpose cannot hide


def test_weights_round_trip(rng):
    w = jnp.asarray(rng.standard_normal(W_SHAPE), jnp.bfloat16)
    g, k, n = W_SHAPE
    row, row_scale, col, col_scale = quantize_mxfp8_weights(w)

    assert row.shape == (g, n, k) and col.shape == (g, k, n)
    assert dequantize_mxfp8(col.reshape(g * k, n), col_scale).shape == (g * k, n)
    assert max_rel_err(dequantize_mxfp8(col.reshape(g * k, n), col_scale), w.reshape(g * k, n)) < TOL
    assert max_rel_err(
        dequantize_mxfp8(row.reshape(g * n, k), row_scale),
        jnp.swapaxes(w, 1, 2).reshape(g * n, k),
    ) < TOL


def test_rowwise_weights_match_quantizing_the_transpose():
    """The rowwise half reduces in ``w``'s layout to skip a transposed temporary.

    That is only a saving if it is the same answer. Blocking along K is a
    property of the values, not of how they are laid out, so quantizing the
    transpose the slow way has to agree bit for bit -- not merely within
    tolerance, since both sides pick from the same set of powers of two.
    """
    w = jnp.asarray(np.random.default_rng(1).standard_normal(W_SHAPE), jnp.bfloat16)
    g, k, n = W_SHAPE
    row, row_scale, _, _ = quantize_mxfp8_weights(w)
    want, want_scale = quantize_mxfp8(jnp.swapaxes(w, 1, 2).reshape(g * n, k))

    assert np.array_equal(
        np.asarray(row.reshape(g * n, k), np.float32), np.asarray(want, np.float32)
    )
    assert np.array_equal(np.asarray(row_scale), np.asarray(want_scale))


def test_weights_reject_unsupported_inputs(rng):
    w = jnp.asarray(rng.standard_normal(W_SHAPE), jnp.bfloat16)
    with pytest.raises(ValueError, match="w must be 3D"):
        quantize_mxfp8_weights(w[0])
    with pytest.raises(ValueError, match=f"multiple of {SCALE_BLOCK}"):
        quantize_mxfp8_weights(w[:, :100])
    with pytest.raises(ValueError, match="must be an fp8 dtype"):
        quantize_mxfp8_weights(w, jnp.bfloat16)


def test_jit(rng):
    x, offs = _inputs(rng)
    out = jax.jit(quantize_mxfp8_grouped)(x, offs)
    deq = dequantize_mxfp8(out["row"], out["row_scale"])
    ro = np.asarray(out["row_offsets"])
    src_off = np.asarray(offs)
    assert max_rel_err(deq[ro[0] : ro[0] + SIZES[0], :N], x[src_off[0] : src_off[0] + SIZES[0]]) < TOL


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(x=jnp.zeros((256,), jnp.bfloat16)), "2D"),
        (dict(x=jnp.zeros((256, 256), jnp.float32)), "bf16 or fp16"),
        (dict(x=jnp.zeros((256, 100), jnp.bfloat16)), f"multiple of {SCALE_BLOCK}"),
    ],
)
def test_rejects_unsupported_inputs(kwargs, message):
    with pytest.raises(ValueError, match=message):
        quantize_mxfp8_grouped(group_offsets=offsets_from_sizes([128, 128]), **kwargs)


def test_rejects_non_fp8_out_dtype(rng):
    x, offs = _inputs(rng)
    with pytest.raises(ValueError, match="fp8"):
        quantize_mxfp8_grouped(x, offs, out_dtype=jnp.bfloat16)


def test_accepts_dtype_objects():
    """out_dtype may be a np.dtype as well as the scalar type."""
    x = jnp.ones((32, 128), jnp.float32)
    q, _ = quantize_mxfp8(x, jnp.dtype("float8_e4m3fn"))
    assert q.dtype == jnp.float8_e4m3fn
