# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 The jax-flydsl Authors.
"""Grouped MXFP8 GEMMs: the NT forward/dgrad shape and the variable-K wgrad.

Every case feeds the kernel operands that are already fp8, and checks it against
the same operands dequantized and multiplied in float32. That deliberately takes
quantization out of the comparison -- both sides see the identical fp8 values, so
what is left is whether the kernel contracts the right elements, applies the
right block scale to each, and lands them in the right place. A transpose,
scale-indexing, or group-bounds bug moves the error by orders of magnitude, well
clear of the output rounding this tolerance allows for.
"""

import pytest

pytest.importorskip("flydsl", reason="requires the FlyDSL compiler wheel")

# Integration test: builds a FlyDSL kernel (imports flydsl at build time).
pytestmark = pytest.mark.integration

import jax
import jax.numpy as jnp
import numpy as np
from tests._numerics import frob_rel_err, offsets_from_sizes

from jax_flydsl.ops.grouped_gemm_mxfp8 import (
    BLOCK_K,
    grouped_gemm_mxfp8_nt,
    grouped_gemm_mxfp8_nt_glu,
    grouped_gemm_mxfp8_wgrad,
)
from jax_flydsl.ops.quantize_mxfp8 import dequantize_mxfp8

# Relative error of the whole result in Frobenius norm. Both operands are exact
# fp8 and the scales are exact powers of two, so the only loss is the fp32
# accumulator being rounded once on the way out to bf16 -- measured at ~1.7e-3,
# and ~2e-4 when the output is fp16 instead.
TOL = 5e-3

# Rowwise padding granularity the quantizer uses, and so the alignment the NT
# path's group offsets arrive with.
ROW_PAD = 64


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def _fp8(rng, shape, dtype=jnp.float8_e4m3fn):
    return jnp.asarray(rng.standard_normal(shape) * 0.5, jnp.float32).astype(dtype)


def _e8m0(rng, free, contract):
    """Random E8M0 scale bytes around 1.0, dword-packed the way the kernel reads them."""
    b = rng.integers(123, 131, size=(free, contract // 32)).astype(np.uint8)
    return jax.lax.bitcast_convert_type(jnp.asarray(b).reshape(-1, 4), jnp.int32)


# --------------------------------------------------------------------------- #
# NT: ragged rows, fixed contraction
# --------------------------------------------------------------------------- #


def _nt_inputs(rng, tight, pad, k=256, n=256, dtype=jnp.float8_e4m3fn):
    """Operands whose padding rows are zeroed, as the quantizer leaves them."""
    g = len(tight)
    offs = offsets_from_sizes(pad)
    m = int(offs[-1])
    a = _fp8(rng, (m, k), dtype)

    rows = np.arange(m)
    live = np.zeros(m, dtype=bool)
    for i in range(g):
        start = int(offs[i])
        live |= (rows >= start) & (rows < start + tight[i])
    a = jnp.where(jnp.asarray(live)[:, None], a.astype(jnp.float32), 0.0).astype(dtype)

    b = _fp8(rng, (g, n, k), dtype)
    return a, _e8m0(rng, m, k), b, _e8m0(rng, g * n, k), offs


def _nt_reference(a, a_scale, b, b_scale, offs, pad):
    """Per-group dequantized matmul, written into the padded row layout."""
    g, n, k = b.shape
    da = dequantize_mxfp8(a, a_scale)
    db = dequantize_mxfp8(b.reshape(g * n, k), b_scale).reshape(g, n, k)
    out = jnp.zeros((a.shape[0], n), jnp.float32)
    for i in range(g):
        start = int(offs[i])
        out = out.at[start : start + pad[i]].set(da[start : start + pad[i]] @ db[i].T)
    return out


@pytest.mark.parametrize(
    "tight, pad",
    [
        ([256, 256], [256, 256]),
        ([200, 300], [256, 320]),  # ragged, each group padded up to ROW_PAD
        ([128] * 4, [128] * 4),
        ([0, 512], [0, 512]),  # an expert that routed nothing
    ],
    ids=["even", "ragged", "g4", "empty_group"],
)
def test_nt_matches_dequantized_matmul(rng, tight, pad):
    args = _nt_inputs(rng, tight, pad)
    got = grouped_gemm_mxfp8_nt(*args)
    assert frob_rel_err(got, _nt_reference(*args, pad)) < TOL


@pytest.mark.parametrize("k", [256, 512], ids=["k256", "k512"])
@pytest.mark.parametrize("n", [192, 256, 512], ids=["n192", "n256", "n512"])
def test_nt_shapes(rng, k, n):
    """N below, at, and above one 256-wide tile; K over more than one K-tile."""
    tight = pad = [256, 256]
    args = _nt_inputs(rng, tight, pad, k=k, n=n)
    got = grouped_gemm_mxfp8_nt(*args)
    assert got.shape == (512, n)
    assert frob_rel_err(got, _nt_reference(*args, pad)) < TOL


def test_nt_group_offsets_are_padded_not_source(rng):
    """The offsets must be the quantizer's padded ones.

    There is no assertion on the source offsets: the padding rows are zero, so
    they compute the same values wherever they write, and differ only in the
    rows past the last source offset, which they leave unwritten. What lands
    there is whatever the allocator left, so no check on it can be stable.
    """
    tight, pad = [200, 300], [256, 320]
    args = _nt_inputs(rng, tight, pad)
    a, a_scale, b, b_scale, padded_offs = args

    right = grouped_gemm_mxfp8_nt(a, a_scale, b, b_scale, padded_offs)
    assert frob_rel_err(right, _nt_reference(*args, pad)) < TOL


def test_nt_tight_writegroup_offsets(rng):
    """A separate write table compacts the padded rows out of the result."""
    tight, pad = [200, 300], [256, 320]
    a, a_scale, b, b_scale, offs = _nt_inputs(rng, tight, pad)
    out_offs = offsets_from_sizes(tight)

    got = grouped_gemm_mxfp8_nt(a, a_scale, b, b_scale, offs, group_offsets_out=out_offs)

    g, n, k = b.shape
    da = dequantize_mxfp8(a, a_scale)
    db = dequantize_mxfp8(b.reshape(g * n, k), b_scale).reshape(g, n, k)
    ref = jnp.concatenate(
        [da[int(offs[i]) : int(offs[i]) + tight[i]] @ db[i].T for i in range(g)]
    )
    assert frob_rel_err(got[: sum(tight)], ref) < TOL


def test_nt_padding_rows_stay_zero(rng):
    """Zero rows in must give zero rows out, or they pollute the next GEMM."""
    tight, pad = [200, 300], [256, 320]
    args = _nt_inputs(rng, tight, pad)
    got = np.asarray(grouped_gemm_mxfp8_nt(*args), np.float32)
    offs = np.asarray(args[-1])

    for i, (t, p) in enumerate(zip(tight, pad)):
        gap = got[offs[i] + t : offs[i] + p]
        assert gap.size and np.abs(gap).max() == 0.0, f"group {i} pad rows are not zero"


# --------------------------------------------------------------------------- #
# wgrad: fixed free dims, ragged contraction
# --------------------------------------------------------------------------- #


def _wgrad_inputs(rng, sizes, out_m=256, out_n=256, dtype=jnp.float8_e4m3fn):
    offs = offsets_from_sizes(sizes)
    m = int(offs[-1])
    return (
        _fp8(rng, (out_m, m), dtype),
        _e8m0(rng, out_m, m),
        _fp8(rng, (out_n, m), dtype),
        _e8m0(rng, out_n, m),
        offs,
    )


def _wgrad_reference(lhs, lhs_scale, rhs, rhs_scale, offs):
    dl, dr = dequantize_mxfp8(lhs, lhs_scale), dequantize_mxfp8(rhs, rhs_scale)
    return jnp.stack(
        [
            dl[:, int(offs[i]) : int(offs[i + 1])] @ dr[:, int(offs[i]) : int(offs[i + 1])].T
            for i in range(len(offs) - 1)
        ]
    )


@pytest.mark.parametrize(
    "sizes",
    [[256, 256], [128, 384], [128] * 4, [0, 512]],
    ids=["even", "uneven", "g4", "empty_group"],
)
def test_wgrad_matches_dequantized_matmul(rng, sizes):
    args = _wgrad_inputs(rng, sizes)
    got = grouped_gemm_mxfp8_wgrad(*args)
    assert got.shape == (len(sizes), 256, 256)
    assert frob_rel_err(got, _wgrad_reference(*args)) < TOL


def test_wgrad_rectangular(rng):
    """OUT_M and OUT_N are independent; a square-only bug would pass otherwise."""
    args = _wgrad_inputs(rng, [256, 256], out_m=512, out_n=256)
    got = grouped_gemm_mxfp8_wgrad(*args)
    assert got.shape == (2, 512, 256)
    assert frob_rel_err(got, _wgrad_reference(*args)) < TOL


def test_wgrad_reduces_only_its_own_group(rng):
    """Each expert contracts over its own tokens and no others.

    Zeroing one group's token span must leave that group's output zero and every
    other group's output untouched -- the property that makes this a *grouped*
    reduction rather than one big one.
    """
    sizes = [256, 256]
    lhs, lhs_scale, rhs, rhs_scale, offs = _wgrad_inputs(rng, sizes)
    full = grouped_gemm_mxfp8_wgrad(lhs, lhs_scale, rhs, rhs_scale, offs)

    masked = jnp.where(
        (jnp.arange(lhs.shape[1]) < sizes[0])[None, :], 0.0, lhs.astype(jnp.float32)
    ).astype(lhs.dtype)
    got = grouped_gemm_mxfp8_wgrad(masked, lhs_scale, rhs, rhs_scale, offs)

    assert np.abs(np.asarray(got[0], np.float32)).max() == 0.0
    assert frob_rel_err(got[1], full[1]) == 0.0


# --------------------------------------------------------------------------- #
# Shared: dtypes, jit, validation
# --------------------------------------------------------------------------- #


def test_e5m2_operands(rng):
    """Gradients arrive as E5M2, which the MFMA takes via a different atom."""
    nt = _nt_inputs(rng, [256, 256], [256, 256], dtype=jnp.float8_e5m2)
    assert frob_rel_err(grouped_gemm_mxfp8_nt(*nt), _nt_reference(*nt, [256, 256])) < TOL

    wg = _wgrad_inputs(rng, [256, 256], dtype=jnp.float8_e5m2)
    assert frob_rel_err(grouped_gemm_mxfp8_wgrad(*wg), _wgrad_reference(*wg)) < TOL


def test_fp16_output(rng):
    nt = _nt_inputs(rng, [256, 256], [256, 256])
    got = grouped_gemm_mxfp8_nt(*nt, out_dtype=jnp.float16)
    assert got.dtype == jnp.float16
    assert frob_rel_err(got, _nt_reference(*nt, [256, 256])) < TOL

    wg = _wgrad_inputs(rng, [256, 256])
    got = grouped_gemm_mxfp8_wgrad(*wg, out_dtype=jnp.float16)
    assert got.dtype == jnp.float16
    assert frob_rel_err(got, _wgrad_reference(*wg)) < TOL


def test_jit(rng):
    nt = _nt_inputs(rng, [256, 256], [256, 256])
    assert frob_rel_err(jax.jit(grouped_gemm_mxfp8_nt)(*nt), _nt_reference(*nt, [256, 256])) < TOL

    wg = _wgrad_inputs(rng, [256, 256])
    assert frob_rel_err(jax.jit(grouped_gemm_mxfp8_wgrad)(*wg), _wgrad_reference(*wg)) < TOL


def test_nt_rejects_unsupported_inputs(rng):
    a, a_scale, b, b_scale, offs = _nt_inputs(rng, [256, 256], [256, 256])

    with pytest.raises(ValueError, match="a must be 2D"):
        grouped_gemm_mxfp8_nt(a.reshape(-1), a_scale, b, b_scale, offs)
    with pytest.raises(ValueError, match="b must be 3D"):
        grouped_gemm_mxfp8_nt(a, a_scale, b[0], b_scale, offs)
    with pytest.raises(ValueError, match="must be fp8"):
        grouped_gemm_mxfp8_nt(a.astype(jnp.bfloat16), a_scale, b, b_scale, offs)
    with pytest.raises(ValueError, match="group_offsets must be"):
        grouped_gemm_mxfp8_nt(a, a_scale, b, b_scale, offs[:-1])
    with pytest.raises(ValueError, match="dword-packed int32"):
        grouped_gemm_mxfp8_nt(a, a_scale.astype(jnp.float32), b, b_scale, offs)
    with pytest.raises(ValueError, match="int32 words"):
        grouped_gemm_mxfp8_nt(a, a_scale[:-1], b, b_scale, offs)


def test_nt_rejects_unaligned_k(rng):
    """K is tiled by 128 with no remainder path."""
    with pytest.raises(ValueError, match=f"multiple of {BLOCK_K}"):
        grouped_gemm_mxfp8_nt(*_nt_inputs(rng, [256, 256], [256, 256], k=320))


def test_wgrad_rejects_unsupported_inputs(rng):
    lhs, lhs_scale, rhs, rhs_scale, offs = _wgrad_inputs(rng, [256, 256])

    with pytest.raises(ValueError, match="must be 2D"):
        grouped_gemm_mxfp8_wgrad(lhs.reshape(-1), lhs_scale, rhs, rhs_scale, offs)
    with pytest.raises(ValueError, match="must be fp8"):
        grouped_gemm_mxfp8_wgrad(lhs.astype(jnp.bfloat16), lhs_scale, rhs, rhs_scale, offs)
    with pytest.raises(ValueError, match="share the token"):
        grouped_gemm_mxfp8_wgrad(lhs[:, :256], lhs_scale, rhs, rhs_scale, offs)
    with pytest.raises(ValueError, match=f"multiple of {BLOCK_K}"):
        grouped_gemm_mxfp8_wgrad(*_wgrad_inputs(rng, [160, 160]))


@pytest.mark.parametrize("op", [grouped_gemm_mxfp8_nt, grouped_gemm_mxfp8_nt_glu])
@pytest.mark.parametrize(
    "bad, message",
    [
        ("a_bf16", "must be fp8"),
        ("k_short", "at least"),
        ("offsets", r"\[G\+1\]"),
        ("out_f32", "bf16 or fp16"),
    ],
)
def test_nt_rejects_bad_operands(rng, op, bad, message):
    """Both NT entry points share one set of checks."""
    a, a_scale, b, b_scale, offs = _nt_inputs(rng, [256, 256], [256, 256])
    kwargs = {}
    if bad == "a_bf16":
        a = a.astype(jnp.bfloat16)
    elif bad == "k_short":
        a, b = a[:, :BLOCK_K], b[:, :, :BLOCK_K]
    elif bad == "offsets":
        offs = offs[:-1]
    else:
        kwargs["out_dtype"] = jnp.float32
    with pytest.raises(ValueError, match=message):
        op(a, a_scale, b, b_scale, offs, **kwargs)
