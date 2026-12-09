# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The jax-flydsl Authors.
"""Gathered A rows in the grouped bf16 NN (forward) and variable-K (wgrad) kernels.

``row_index`` makes row ``r`` of the A operand ``a_src[row_index[r]]``, read by the kernel's own A loads. The
contract is bitwise equality with gathering first (zeros for an index outside ``[0, R)``) and running the plain
kernel, so every check here is exact, plus a float32 reference to rule out a bug both paths share.
"""

import pytest

pytest.importorskip("flydsl", reason="requires the FlyDSL compiler wheel")

# Integration test: builds a FlyDSL kernel (imports flydsl at build time).
pytestmark = pytest.mark.integration

import jax
import jax.numpy as jnp
import numpy as np
from tests._numerics import max_rel_err

from jax_flydsl.ops.grouped_gemm_bf16 import grouped_gemm_bf16_nn, grouped_gemm_bf16_wgrad

TOL = 8e-3
K = 256
N = 512
R = 700  # source rows
M = 1100  # output rows; the groups fill fewer, so the rows past the last group are checked too
# Crosses 256-row tiles, holds an empty group, none tile- or 64-aligned.
SIZES = [300, 77, 0, 135, 410]

# (sizes, source rows R, output rows M)
CASES = {
    "ragged": (SIZES, R, M),
    "r_gt_m": (SIZES, 3000, M),
    "tile_edges": ([1, 255, 256, 257], 500, 800),
    "empty_ends": ([0, 300, 0, 0, 200, 0], 400, 600),
}


def _gather(src, row_index):
    valid = (row_index >= 0) & (row_index < src.shape[0])
    rows = jnp.take(src, jnp.clip(row_index, 0, src.shape[0] - 1), axis=0)
    return jnp.where(valid[:, None], rows, jnp.zeros_like(rows))


def _case(rng, sizes=SIZES, k=K, n=N, r=R, m=M, bad_fraction=0.05):
    """Source, weights, offsets and an index that is ascending inside each group with some out-of-range rows."""
    g = len(sizes)
    offs = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int32)
    assert offs[-1] <= m
    idx = np.full(m, r, np.int32)  # rows past the last group: out of range
    for e in range(g):
        lo, hi = offs[e], offs[e + 1]
        idx[lo:hi] = np.sort(rng.choice(r, hi - lo, replace=hi - lo > r))
    bad = rng.random(m) < bad_fraction
    idx[bad] = rng.choice(np.array([-1, r, r + 5, 2**30], np.int32), int(bad.sum()))
    src = jnp.asarray(rng.standard_normal((r, k)) / 4, jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((g, k, n)) / 4, jnp.bfloat16)
    dy = jnp.asarray(rng.standard_normal((m, n)) / 4, jnp.bfloat16)
    return src, w, jnp.asarray(offs), jnp.asarray(idx), dy


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def _nn_ref(src, idx, w, offs):
    """float32 reference: gathered rows times their expert's weights, zero outside the groups."""
    a = np.asarray(_gather(src, idx), np.float32)
    w32 = np.asarray(w, np.float32)
    offs = np.asarray(offs)
    out = np.zeros((a.shape[0], w32.shape[2]), np.float32)
    for e in range(w32.shape[0]):
        out[offs[e] : offs[e + 1]] = a[offs[e] : offs[e + 1]] @ w32[e]
    return out


@pytest.mark.parametrize("case", list(CASES))
def test_nn_gather_is_bitwise_gather_then_gemm(rng, case):
    sizes, r, m = CASES[case]
    src, w, offs, idx, _ = _case(rng, sizes=sizes, r=r, m=m)
    got = grouped_gemm_bf16_nn(src, w, offs, row_index=idx)
    want = grouped_gemm_bf16_nn(_gather(src, idx), w, offs)
    assert got.shape == (m, N) and got.dtype == jnp.bfloat16
    np.testing.assert_array_equal(np.asarray(got).view(np.uint16), np.asarray(want).view(np.uint16))
    assert not np.any(np.asarray(got[int(offs[-1]) :], np.float32))  # rows past the last group
    assert max_rel_err(got, _nn_ref(src, idx, w, offs)) < TOL


def test_nn_gather_jit_matches_eager(rng):
    src, w, offs, idx, _ = _case(rng)
    eager = grouped_gemm_bf16_nn(src, w, offs, row_index=idx)
    jitted = jax.jit(lambda s, ww, o, i: grouped_gemm_bf16_nn(s, ww, o, row_index=i))(src, w, offs, idx)
    np.testing.assert_array_equal(np.asarray(eager).view(np.uint16), np.asarray(jitted).view(np.uint16))


def test_nn_gather_out_of_range_rows_read_zero(rng):
    """Every index out of range: the whole output must be exactly zero, whatever the source holds."""
    src, w, offs, _, _ = _case(rng)
    src = jnp.full_like(src, 1e4)
    idx = jnp.where(jnp.arange(M) % 2 == 0, -1, R).astype(jnp.int32)
    got = grouped_gemm_bf16_nn(src, w, offs, row_index=idx)
    assert not np.any(np.asarray(got, np.float32))


def test_nn_gather_ragged_n(rng):
    """N off the 256 tile, so the tail store path runs."""
    src, w, offs, idx, _ = _case(rng, n=320)
    got = grouped_gemm_bf16_nn(src, w, offs, row_index=idx)
    want = grouped_gemm_bf16_nn(_gather(src, idx), w, offs)
    np.testing.assert_array_equal(np.asarray(got).view(np.uint16), np.asarray(want).view(np.uint16))


def test_nn_gather_wide_index_does_not_wrap(rng):
    """An int64 index past 2**32 reads zeros; truncating it to int32 would read row 5."""
    src, w, offs, idx, _ = _case(rng, bad_fraction=0.0)
    live = int(offs[-1])
    with jax.enable_x64(True):
        wide = jnp.asarray(np.asarray(idx), jnp.int64).at[: live : 3].set(2**32 + 5)
        got = grouped_gemm_bf16_nn(src, w, offs, row_index=wide)
        want = grouped_gemm_bf16_nn(_gather(src, wide), w, offs)
    np.testing.assert_array_equal(np.asarray(got).view(np.uint16), np.asarray(want).view(np.uint16))
    assert not np.any(np.asarray(got[: live : 3], np.float32))


def _wgrad_ref(src, idx, dy, offs, sizes, trans_c):
    a = np.asarray(_gather(src, idx), np.float32)
    b = np.asarray(dy, np.float32)
    ref = []
    for e, n in enumerate(sizes):
        s = int(offs[e])
        m = a[s : s + n].T @ b[s : s + n]
        ref.append(m.T if trans_c else m)
    return np.stack(ref)


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("trans_c", [False, True])
def test_wgrad_gather_is_bitwise_gather_then_wgrad(rng, case, trans_c):
    sizes, r, m = CASES[case]
    src, _, offs, idx, dy = _case(rng, sizes=sizes, r=r, m=m)
    gs = jnp.asarray(sizes, jnp.int32)
    got = grouped_gemm_bf16_wgrad(src, dy, offs, gs, trans_c=trans_c, a_row_index=idx)
    want = grouped_gemm_bf16_wgrad(_gather(src, idx), dy, offs, gs, trans_c=trans_c)
    assert got.shape == want.shape
    np.testing.assert_array_equal(np.asarray(got).view(np.uint16), np.asarray(want).view(np.uint16))
    assert max_rel_err(got, _wgrad_ref(src, idx, dy, offs, sizes, trans_c)) < TOL
    for e, n in enumerate(sizes):
        if n == 0:
            assert not np.any(np.asarray(got[e], np.float32))


def test_wgrad_gather_padded_group_sizes(rng):
    """group_sizes below the spans: the padded rows of each span must not be read."""
    src, _, offs, idx, dy = _case(rng)
    valid = [max(0, s - 40) for s in SIZES]
    gs = jnp.asarray(valid, jnp.int32)
    got = grouped_gemm_bf16_wgrad(src, dy, offs, gs, a_row_index=idx)
    want = grouped_gemm_bf16_wgrad(_gather(src, idx), dy, offs, gs)
    np.testing.assert_array_equal(np.asarray(got).view(np.uint16), np.asarray(want).view(np.uint16))
    assert max_rel_err(got, _wgrad_ref(src, idx, dy, offs, valid, False)) < TOL


def test_wgrad_gather_never_reads_past_the_group(rng):
    """A poisoned source tail no live row points at: reading it past a group's count would show."""
    src, _, offs, idx, dy = _case(rng, bad_fraction=0.0)
    src = src.at[R - 50 :].set(1e4)
    idx = jnp.where(idx >= R - 50, 0, idx)
    live = int(offs[-1])
    idx = idx.at[live:].set(R - 1)  # rows past the groups point at the poison
    gs = jnp.asarray(SIZES, jnp.int32)
    got = grouped_gemm_bf16_wgrad(src, dy, offs, gs, a_row_index=idx)
    want = grouped_gemm_bf16_wgrad(_gather(src, idx), dy, offs, gs)
    np.testing.assert_array_equal(np.asarray(got).view(np.uint16), np.asarray(want).view(np.uint16))
    assert float(jnp.abs(got.astype(jnp.float32)).max()) < 100.0


def test_rejects_bad_row_index(rng):
    src, w, offs, idx, dy = _case(rng)
    with pytest.raises(ValueError, match="row_index"):
        grouped_gemm_bf16_nn(src, w, offs, row_index=idx.reshape(-1, 2))
    with pytest.raises(ValueError, match="row_index"):
        grouped_gemm_bf16_nn(src, w, offs, row_index=idx.astype(jnp.float32))
    with pytest.raises(ValueError, match="row dim"):
        grouped_gemm_bf16_wgrad(src, dy[:-1], offs, a_row_index=idx)
