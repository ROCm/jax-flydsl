# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 The jax-flydsl Authors.
"""Grouped bf16 GEMM: the NT forward, NN dgrad and variable-K wgrad kernels, and the VJP."""

import pytest

pytest.importorskip("flydsl", reason="requires the FlyDSL compiler wheel")

# Integration test: builds a FlyDSL kernel (imports flydsl at build time).
pytestmark = pytest.mark.integration

import jax
import jax.numpy as jnp
import numpy as np
from tests._numerics import max_rel_err

from jax_flydsl.ops.grouped_gemm_bf16 import (
    grouped_gemm_bf16,
    grouped_gemm_bf16_nn,
    grouped_gemm_bf16_nt,
    grouped_gemm_bf16_wgrad,
)

OUT_M = 256
OUT_N = 512  # deliberately != OUT_M, so a transposed store cannot pass
G = 4
SPAN = 128  # padded rows reserved per expert
ROWS = G * SPAN

TOL = 8e-3

# Ragged and unaligned on purpose: 96 and 32 are short spans, and the kernel
# must handle a group whose row count is not a multiple of the K tile.
RAGGED = [128, 96, 64, 32]


@pytest.fixture
def offsets():
    return jnp.asarray([g * SPAN for g in range(G + 1)], jnp.int32)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def _operands(rng, sizes=None, poison=None):
    """Random a/b. If poison is given, every padding row is set to that value."""
    a = rng.standard_normal((ROWS, OUT_M)) / 8
    b = rng.standard_normal((ROWS, OUT_N)) / 8
    if poison is not None:
        for g, n in enumerate(sizes):
            a[g * SPAN + n : (g + 1) * SPAN] = poison
            b[g * SPAN + n : (g + 1) * SPAN] = poison
    return jnp.asarray(a, jnp.bfloat16), jnp.asarray(b, jnp.bfloat16)


def _reference(a, b, offsets, sizes, trans_c=False):
    out = []
    for g, n in enumerate(sizes):
        s = int(offsets[g])
        m = np.asarray(a[s : s + n], np.float32).T @ np.asarray(b[s : s + n], np.float32)
        out.append(m.T if trans_c else m)
    return np.stack(out)


@pytest.mark.parametrize(
    "sizes",
    [
        pytest.param([SPAN] * G, id="full_spans"),
        pytest.param(RAGGED, id="ragged"),
        pytest.param([100, 77, 128, 5], id="unaligned"),
    ],
)
def test_matches_per_group_reference(rng, offsets, sizes):
    a, b = _operands(rng)
    got = grouped_gemm_bf16_wgrad(a, b, offsets, jnp.asarray(sizes, jnp.int32))
    assert got.shape == (G, OUT_M, OUT_N)
    assert got.dtype == jnp.bfloat16
    assert max_rel_err(got, _reference(a, b, offsets, sizes)) < TOL


@pytest.mark.parametrize("groups", [64, 65, 96, 128, 256])
@pytest.mark.parametrize("trans_c", [False, True])
def test_more_groups_than_a_wave(rng, groups, trans_c):
    """The dispatch order is ranked one group per lane of a 64-lane wave; every group must still be computed once."""
    out_m, out_n = 128, 256
    sizes = rng.integers(0, 160, groups)
    offs = jnp.asarray(np.concatenate([[0], np.cumsum(sizes)]), jnp.int32)
    m = int(offs[-1])
    a = jnp.asarray(rng.standard_normal((m, out_m)) / 8, jnp.bfloat16)
    b = jnp.asarray(rng.standard_normal((m, out_n)) / 8, jnp.bfloat16)
    got = np.asarray(grouped_gemm_bf16_wgrad(a, b, offs, trans_c=trans_c), np.float32)
    want = _reference(a, b, offs, sizes, trans_c=trans_c)
    err = np.abs(got - want).max(axis=(1, 2)) / (np.abs(want).max() + 1e-9)
    assert not np.nonzero(err > TOL)[0].tolist()


def test_padding_is_never_read(rng, offsets):
    """Each expert's unused tail is filled with 1e4; reading any of it would
    swamp the result, so a correct output proves masked_k bounds the K loop."""
    a, b = _operands(rng, RAGGED, poison=1e4)
    got = grouped_gemm_bf16_wgrad(a, b, offsets, jnp.asarray(RAGGED, jnp.int32))
    assert max_rel_err(got, _reference(a, b, offsets, RAGGED)) < TOL
    assert float(jnp.abs(got.astype(jnp.float32)).max()) < 100.0


def test_empty_group_yields_zeros(rng, offsets):
    """An expert that routed no tokens must produce zeros, not stale memory."""
    sizes = [128, 0, 64, 32]
    a, b = _operands(rng, sizes, poison=1e4)
    got = grouped_gemm_bf16_wgrad(a, b, offsets, jnp.asarray(sizes, jnp.int32))
    assert jnp.all(got[1] == 0)
    assert max_rel_err(got, _reference(a, b, offsets, sizes)) < TOL


def test_trans_c_transposes_each_group(rng, offsets):
    a, b = _operands(rng)
    got = grouped_gemm_bf16_wgrad(a, b, offsets, jnp.asarray(RAGGED, jnp.int32), trans_c=True)
    assert got.shape == (G, OUT_N, OUT_M)
    assert max_rel_err(got, _reference(a, b, offsets, RAGGED, trans_c=True)) < TOL


def test_rejects_mismatched_rows(rng, offsets):
    a = jnp.zeros((ROWS, OUT_M), jnp.bfloat16)
    b = jnp.zeros((ROWS + 64, OUT_N), jnp.bfloat16)
    with pytest.raises(ValueError, match="row"):
        grouped_gemm_bf16_wgrad(a, b, offsets, jnp.asarray(RAGGED, jnp.int32))


def test_ragged_out_m(rng, offsets):
    """OUT_M off the 256 tile: the last M block is over-launched and its tail dropped."""
    a = jnp.asarray(rng.standard_normal((ROWS, 192)) / 8, jnp.bfloat16)
    b = jnp.asarray(rng.standard_normal((ROWS, OUT_N)) / 8, jnp.bfloat16)
    got = grouped_gemm_bf16_wgrad(a, b, offsets, jnp.asarray(RAGGED, jnp.int32))
    assert got.shape == (G, 192, OUT_N)
    assert max_rel_err(got, _reference(a, b, offsets, RAGGED)) < TOL


def test_rejects_bad_offsets_length(rng, offsets):
    a, b = _operands(rng)
    with pytest.raises(ValueError, match="G\\+1"):
        grouped_gemm_bf16_wgrad(a, b, offsets[:-1], jnp.asarray(RAGGED, jnp.int32))


# --------------------------------------------------------------------------- #
# NT forward, NN dgrad and the VJP: tight offsets, tokens stacked with no padding
# --------------------------------------------------------------------------- #

K = 128
N = 256
# Crosses a 256-row tile, holds an empty expert, and none is tile-aligned.
TIGHT = [300, 77, 0, 135]


def _tight(rng, sizes=TIGHT):
    offs = jnp.asarray(np.concatenate([[0], np.cumsum(sizes)]), jnp.int32)
    m = int(offs[-1])
    a = jnp.asarray(rng.standard_normal((m, K)) / 4, jnp.bfloat16)
    b = jnp.asarray(rng.standard_normal((len(sizes), N, K)) / 4, jnp.bfloat16)
    dout = jnp.asarray(rng.standard_normal((m, N)) / 4, jnp.bfloat16)
    return a, b, offs, dout


def _ragged_ref(a, b, offs):
    """fp32 per-row reference, differentiable: each row multiplies its own expert's weight."""
    gid = jnp.searchsorted(offs, jnp.arange(a.shape[0]), side="right") - 1
    return jnp.einsum("mk,mnk->mn", a.astype(jnp.float32), b.astype(jnp.float32)[gid])


def test_nt_matches_reference(rng):
    a, b, offs, _ = _tight(rng)
    got = grouped_gemm_bf16_nt(a, b, offs)
    assert got.shape == (a.shape[0], N) and got.dtype == jnp.bfloat16
    assert max_rel_err(got, _ragged_ref(a, b, offs)) < TOL


def test_nn_matches_reference(rng):
    a, b, offs, dout = _tight(rng)
    # dgrad's shape: contract over N against b[g] read as [N, K].
    got = grouped_gemm_bf16_nn(dout, b, offs)
    assert got.shape == a.shape
    assert max_rel_err(got, _ragged_ref(dout, jnp.swapaxes(b, 1, 2), offs)) < TOL


def test_vjp_matches_autodiff(rng):
    a, b, offs, dout = _tight(rng)
    b = jnp.swapaxes(b, 1, 2)  # the differentiable op takes [G, K, N], like ragged_dot
    out, vjp = jax.vjp(lambda x, w: grouped_gemm_bf16(x, w, offs), a, b)
    ref = lambda x, w: _ragged_ref(x, jnp.swapaxes(w, 1, 2), offs)
    ref_out, ref_vjp = jax.vjp(ref, a.astype(jnp.float32), b.astype(jnp.float32))
    da, db = vjp(dout)
    ref_da, ref_db = ref_vjp(dout.astype(jnp.float32))
    assert max_rel_err(out, ref_out) < TOL
    assert max_rel_err(da, ref_da) < TOL
    assert max_rel_err(db, ref_db) < TOL
    # The empty expert gets no gradient.
    assert jnp.all(db[2] == 0)


def test_rows_past_the_groups_are_zero_with_their_gradient(rng):
    """A capacity-padded tail: the kernels never write it, so the op must zero it, forward and backward."""
    a, b, offs, dout = _tight(rng)
    a = jnp.concatenate([a, jnp.ones((300, K), a.dtype)])
    dout = jnp.concatenate([dout, jnp.ones((300, N), dout.dtype)])
    out, vjp = jax.vjp(lambda x: grouped_gemm_bf16(x, jnp.swapaxes(b, 1, 2), offs), a)
    (da,) = vjp(dout)
    assert jnp.all(out[-300:] == 0) and jnp.all(da[-300:] == 0)


def _padded(rng):
    """Tight inputs with rows outside the groups at both ends: 40 before offsets[0], 300 after offsets[-1]."""
    a, b, offs, dout = _tight(rng)
    lead, tail = 40, 300
    a = jnp.concatenate([jnp.ones((lead, K), a.dtype), a, jnp.ones((tail, K), a.dtype)])
    dout = jnp.concatenate([jnp.ones((lead, N), dout.dtype), dout, jnp.ones((tail, N), dout.dtype)])
    return a, b, offs + lead, dout, (lead, a.shape[0] - tail)


@pytest.mark.parametrize("layout", ["nt", "nn"])
def test_rows_outside_the_groups_are_zero_by_default(rng, layout):
    a, b, offs, dout, (lo, hi) = _padded(rng)
    out = grouped_gemm_bf16_nt(a, b, offs) if layout == "nt" else grouped_gemm_bf16_nn(dout, b, offs)
    assert jnp.all(out[:lo] == 0) and jnp.all(out[hi:] == 0)


@pytest.mark.parametrize("layout", ["nt", "nn"])
def test_zero_outside_groups_false_keeps_the_rows_inside(rng, layout):
    """The opt-out skips only the zeroing pass. The rows outside are never written, so they are not compared."""
    a, b, offs, dout, (lo, hi) = _padded(rng)
    op = grouped_gemm_bf16_nt if layout == "nt" else grouped_gemm_bf16_nn
    x = a if layout == "nt" else dout
    want = op(x, b, offs)
    got = op(x, b, offs, zero_outside_groups=False)
    np.testing.assert_array_equal(np.asarray(got[lo:hi]).view(np.uint16), np.asarray(want[lo:hi]).view(np.uint16))


@pytest.mark.parametrize("zero", [True, False])
@pytest.mark.parametrize(
    "raw",
    [[-40, 300, 377, 377, 512], [0, 400, 300, 377, 512], [0, 300, 377, 377, 9000]],
    ids=["negative", "non-monotonic", "past-the-rows"],
)
def test_bad_offsets_are_clamped_either_way(rng, raw, zero):
    """Out-of-range offsets give the groups of their clamped values, never an out-of-bounds access."""
    a, b, _, _ = _tight(rng)
    rows = a.shape[0]
    raw = jnp.asarray(raw, jnp.int32)
    clamped = jax.lax.cummax(jnp.clip(raw, 0, rows))
    got = grouped_gemm_bf16_nt(a, b, raw, zero_outside_groups=zero)
    lo, hi = int(clamped[0]), int(clamped[-1])
    assert max_rel_err(got[lo:hi], _ragged_ref(a, b, clamped)[lo:hi]) < TOL
    if zero:
        assert jnp.all(got[:lo] == 0) and jnp.all(got[hi:] == 0)


@pytest.mark.parametrize("layout", ["nt", "nn"])
def test_zero_outside_groups_false_drops_the_output_select(rng, layout):
    """The point of the opt-out: no elementwise pass over the [M, N] output in the lowered program."""
    a, b, offs, dout, _ = _padded(rng)
    op = grouped_gemm_bf16_nt if layout == "nt" else grouped_gemm_bf16_nn
    x = a if layout == "nt" else dout
    out_type = f"tensor<{x.shape[0]}x{N if layout == 'nt' else K}xbf16>"

    def selects(zero):
        hlo = jax.jit(lambda x_, o_: op(x_, b, o_, zero_outside_groups=zero)).lower(x, offs).as_text()
        return sum(1 for line in hlo.splitlines() if "stablehlo.select" in line and line.rstrip().endswith(out_type))

    assert selects(True) >= 1
    assert selects(False) == 0


def test_jit_matches_eager(rng):
    a, b, offs, dout = _tight(rng)
    b = jnp.swapaxes(b, 1, 2)
    loss = lambda x, w: jnp.vdot(grouped_gemm_bf16(x, w, offs).astype(jnp.float32), dout.astype(jnp.float32))
    eager = jax.grad(loss, argnums=(0, 1))(a, b)
    jitted = jax.jit(jax.grad(loss, argnums=(0, 1)))(a, b)
    for e, j in zip(eager, jitted):
        assert np.array_equal(np.asarray(e, np.float32), np.asarray(j, np.float32))


def test_nt_rejects_k_below_two_tiles(rng):
    a = jnp.zeros((64, 64), jnp.bfloat16)
    b = jnp.zeros((2, N, 64), jnp.bfloat16)
    with pytest.raises(ValueError, match="at least 128"):
        grouped_gemm_bf16_nt(a, b, jnp.asarray([0, 32, 64], jnp.int32))


def test_nt_rejects_unaligned_k(rng):
    a = jnp.zeros((64, 96), jnp.bfloat16)
    b = jnp.zeros((2, N, 96), jnp.bfloat16)
    with pytest.raises(ValueError, match="multiple of 64"):
        grouped_gemm_bf16_nt(a, b, jnp.asarray([0, 32, 64], jnp.int32))
