# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The jax-flydsl Authors.
"""Grouped bf16 GEMMs (nn, nt) with the row-scatter epilogue, bit for bit against the plain kernels.

The reference is the plain op's C and, for each scattered row, ``bf16(f32(C[r]) * scale[r] + 0.0)`` computed on the
host. NaN bit patterns are compared as "both NaN"; every other value bit for bit.
"""

import importlib

import pytest

pytest.importorskip("flydsl", reason="requires the FlyDSL compiler wheel")

# Integration test: builds a FlyDSL kernel (imports flydsl at build time).
pytestmark = pytest.mark.integration

import jax
import jax.numpy as jnp
import numpy as np

from jax_flydsl.ops.grouped_gemm_bf16 import (
    grouped_gemm_bf16_nn,
    grouped_gemm_bf16_nn_scatter,
    grouped_gemm_bf16_nt,
    grouped_gemm_bf16_nt_scatter,
)

# jax_flydsl.ops re-exports an op named grouped_gemm_bf16, which shadows the module attribute.
grouped_ops = importlib.import_module("jax_flydsl.ops.grouped_gemm_bf16")

M, K, N, G = 1280, 256, 512, 4
Q = 1500  # destination rows; more than M, so some are never written
# Ragged, with an empty group, a group shorter than one tile and rows past the last group.
SIZES = [300, 0, 37, 700]

_OPS = {
    "nn": (grouped_gemm_bf16_nn, grouped_gemm_bf16_nn_scatter),
    "nt": (grouped_gemm_bf16_nt, grouped_gemm_bf16_nt_scatter),
}

# (M, K, N, sizes, Q): an odd K tile count, K_ITERS == 2, Q < M, and no live row at all.
SHAPES = {
    "base": (M, K, N, SIZES, Q),
    "odd_k_wide_n": (1100, 1344, 2560, [257, 0, 511, 199], 900),
    "k128": (700, 128, 256, [0, 300, 256, 100], 500),
    "q_lt_m": (1280, 256, 512, [600, 0, 513, 100], 400),
    "all_empty": (512, 256, 512, [0, 0, 0], 300),
}


def _bits(x):
    return np.asarray(jax.device_get(x)).view(np.uint16)


def _assert_bits(got, want):
    got = np.asarray(jax.device_get(got))
    want = np.asarray(jax.device_get(want))
    g, w = got.astype(np.float32), want.astype(np.float32)
    np.testing.assert_array_equal(np.isnan(g), np.isnan(w))
    live = ~np.isnan(w)
    np.testing.assert_array_equal(got.view(np.uint16)[live], want.view(np.uint16)[live])


def _expected_dst(c_rows, scale):
    """bf16(f32(bf16 C row) * scale + 0.0): float32 on the host, rounded once."""
    v = np.asarray(jax.device_get(c_rows)).astype(np.float32)
    with np.errstate(invalid="ignore", over="ignore"):
        if scale is not None:
            v = v * np.asarray(scale, np.float32)[:, None]
        return (v + np.float32(0.0)).astype(jnp.bfloat16)


def _case(layout, seed, shape="base", fraction=0.8):
    m, k, n, sizes, q = SHAPES[shape]
    g = len(sizes)
    rng = np.random.default_rng(seed)
    a = jnp.asarray(rng.standard_normal((m, k)), jnp.bfloat16)
    b = jnp.asarray(rng.standard_normal((g, k, n) if layout == "nn" else (g, n, k)) / 16, jnp.bfloat16)
    offsets = jnp.asarray(np.concatenate([[0], np.cumsum(sizes)]), jnp.int32)
    total = int(offsets[-1])
    # An injective map of most computed rows into dst rows [0, q - 5), leaving some dst rows unwritten. Rows past the
    # last group get the destinations q - 5 .. q - 1, which no computed row uses and which must never be written
    # because the kernel does not visit those rows.
    dst_row = np.full((m,), -1, np.int32)
    picked = rng.choice(total, size=min(int(fraction * total), int(0.9 * (q - 5))), replace=False)
    dst_row[picked] = rng.choice(q - 5, size=picked.size, replace=False)
    dst_row[total : total + 5] = q - 1 - np.arange(min(5, m - total))
    # Signed zeros and a zero scale.
    scale = rng.uniform(0.05, 1.0, size=(m,)).astype(np.float32)
    scale[:3] = 0.0
    return dict(a=a, b=b, offsets=offsets, total=total, dst_row=dst_row, scale=scale, m=m, n=n, q=q)


def _check(case, c, dst, ref_c, store_c, dst0, scale, dst_row=None):
    """C and dst against the plain kernel's C; ``dst0`` is dst before the call (bits)."""
    m, q = case["m"], case["q"]
    dst_row = case["dst_row"] if dst_row is None else np.asarray(dst_row)
    computed = np.arange(m) < case["total"]
    scattered = computed & (dst_row >= 0) & (dst_row < q)
    if store_c == "none":
        assert c is None
    elif store_c == "all":
        _assert_bits(c, ref_c)  # zero outside the groups, like the plain op
    else:
        keep = computed & ~scattered
        _assert_bits(np.asarray(jax.device_get(c))[keep], np.asarray(jax.device_get(ref_c))[keep])
    want = np.asarray(dst0).view(jnp.bfloat16).copy()
    rows = np.nonzero(scattered)[0]
    want[dst_row[rows]] = _expected_dst(np.asarray(jax.device_get(ref_c))[rows], None if scale is None else scale[rows])
    _assert_bits(dst, want)


@pytest.mark.parametrize("layout", ["nn", "nt"])
@pytest.mark.parametrize("with_scale", [True, False])
@pytest.mark.parametrize("store_c", ["all", "unscattered", "none"])
def test_scatter_matches_plain_kernel_bitwise(layout, with_scale, store_c):
    plain, scatter = _OPS[layout]
    case = _case(layout, seed=1)
    ref_c = plain(case["a"], case["b"], case["offsets"])
    sentinel = jnp.full((Q, N), -7.0, jnp.bfloat16)
    scale = case["scale"] if with_scale else None
    c, dst = jax.jit(scatter, static_argnames=("store_c",))(
        case["a"], case["b"], case["offsets"], jnp.asarray(case["dst_row"]),
        row_scale=None if scale is None else jnp.asarray(scale), dst=sentinel, store_c=store_c,
    )
    _check(case, c, dst, ref_c, store_c, _bits(sentinel), scale)


@pytest.mark.parametrize("layout", ["nn", "nt"])
@pytest.mark.parametrize("shape", ["odd_k_wide_n", "k128", "q_lt_m", "all_empty"])
@pytest.mark.parametrize("store_c", ["all", "unscattered"])
def test_other_shapes(layout, shape, store_c):
    plain, scatter = _OPS[layout]
    case = _case(layout, seed=5, shape=shape)
    ref_c = plain(case["a"], case["b"], case["offsets"])
    sentinel = jnp.full((case["q"], case["n"]), 3.0, jnp.bfloat16)
    c, dst = scatter(
        case["a"], case["b"], case["offsets"], jnp.asarray(case["dst_row"]),
        row_scale=jnp.asarray(case["scale"]), dst=sentinel, store_c=store_c,
    )
    _check(case, c, dst, ref_c, store_c, _bits(sentinel), case["scale"])


@pytest.mark.parametrize("layout", ["nn", "nt"])
@pytest.mark.parametrize("shape", ["base", "all_empty"])
def test_fresh_dst_is_zero_where_unscattered(layout, shape):
    plain, scatter = _OPS[layout]
    case = _case(layout, seed=2, shape=shape)
    ref_c = plain(case["a"], case["b"], case["offsets"])
    c, dst = scatter(
        case["a"], case["b"], case["offsets"], jnp.asarray(case["dst_row"]),
        row_scale=jnp.asarray(case["scale"]), dst_rows=case["q"],
    )
    zeros = np.zeros((case["q"], case["n"]), np.uint16)
    _check(case, c, dst, ref_c, "all", zeros, case["scale"])


@pytest.mark.parametrize("layout", ["nn", "nt"])
def test_zero_outside_groups_false(layout):
    """The opt-out keeps C bitwise inside the groups and dst unchanged, and drops the [M, N] select."""
    case = _case(layout, 11)
    scatter = _OPS[layout][1]
    args = (case["a"], case["b"], case["offsets"], jnp.asarray(case["dst_row"]))
    c0, d0 = scatter(*args, dst_rows=case["q"])
    c1, d1 = scatter(*args, dst_rows=case["q"], zero_outside_groups=False)
    inside = np.arange(case["m"]) < case["total"]
    np.testing.assert_array_equal(_bits(c1)[inside], _bits(c0)[inside])
    np.testing.assert_array_equal(_bits(d1), _bits(d0))
    out_type = f"tensor<{case['m']}x{case['n']}xbf16>"

    def selects(zero):
        f = jax.jit(lambda *x: scatter(*x, dst_rows=case["q"], zero_outside_groups=zero)[0])
        hlo = f.lower(*args).as_text()
        return sum(1 for ln in hlo.splitlines() if "stablehlo.select" in ln and ln.rstrip().endswith(out_type))

    assert selects(True) >= 1
    assert selects(False) == 0


@pytest.mark.parametrize("layout", ["nn", "nt"])
@pytest.mark.parametrize("store_c", ["all", "unscattered"])
def test_out_of_range_dst_row_is_not_scattered(layout, store_c):
    """Entries >= Q, including ones whose byte offset passes 2**31 or wraps 2**32, are dropped and, under
    store_c="unscattered", kept in C."""
    plain, scatter = _OPS[layout]
    case = _case(layout, seed=6)
    row_bytes = 2 * N
    dst_row = case["dst_row"].copy()
    bad = [Q, Q + 1, 2**31 // row_bytes, 2**32 // row_bytes + 3, 2**31 - 1]
    dst_row[10 : 10 + len(bad)] = bad
    ref_c = plain(case["a"], case["b"], case["offsets"])
    sentinel = jnp.full((Q, N), -7.0, jnp.bfloat16)
    c, dst = scatter(
        case["a"], case["b"], case["offsets"], jnp.asarray(dst_row),
        row_scale=jnp.asarray(case["scale"]), dst=sentinel, store_c=store_c,
    )
    _check(case, c, dst, ref_c, store_c, _bits(sentinel), case["scale"], dst_row=dst_row)


@pytest.mark.parametrize("layout", ["nn", "nt"])
@pytest.mark.parametrize("store_c", ["all", "unscattered"])
def test_kernel_masks_unmapped_dst_row(layout, store_c, monkeypatch):
    """The kernel's own 0 <= drow < Q mask, with the op's host-side mapping bypassed: raw int32 entries >= Q,
    including one whose i32 byte offset wraps onto row 3, are dropped and, under store_c="unscattered", kept in C."""
    plain, scatter = _OPS[layout]
    case = _case(layout, seed=12)
    row_bytes = 2 * N
    wrap = 2**32 // row_bytes + 3
    assert (wrap * row_bytes) % 2**32 == 3 * row_bytes
    dst_row = case["dst_row"].copy()
    dst_row[dst_row == 3] = -1
    bad = [Q, Q + 7, 2**31 // row_bytes, wrap, 2**31 - 1, -2]
    dst_row[10 : 10 + len(bad)] = bad
    monkeypatch.setattr(grouped_ops, "_dst_row_i32", lambda name, d, total_m, q: d.astype(jnp.int32))
    ref_c = plain(case["a"], case["b"], case["offsets"])
    sentinel = jnp.full((Q, N), -7.0, jnp.bfloat16)
    c, dst = scatter(
        case["a"], case["b"], case["offsets"], jnp.asarray(dst_row),
        row_scale=jnp.asarray(case["scale"]), dst=sentinel, store_c=store_c,
    )
    _check(case, c, dst, ref_c, store_c, _bits(sentinel), case["scale"], dst_row=dst_row)
    assert np.all(_bits(dst)[3] == _bits(sentinel)[3])


def test_wide_dst_row_does_not_wrap():
    """An int64 entry 2**32 + 5 must not land on row 5."""
    plain, scatter = _OPS["nn"]
    with jax.enable_x64(True):
        case = _case("nn", seed=7)
        dst_row = case["dst_row"].astype(np.int64)
        dst_row[dst_row == 5] = -1
        dst_row[20] = 2**32 + 5
        ref_c = plain(case["a"], case["b"], case["offsets"])
        sentinel = jnp.full((Q, N), -7.0, jnp.bfloat16)
        c, dst = scatter(
            case["a"], case["b"], case["offsets"], jnp.asarray(dst_row, jnp.int64),
            row_scale=jnp.asarray(case["scale"]), dst=sentinel, store_c="unscattered",
        )
    _check(case, c, dst, ref_c, "unscattered", _bits(sentinel), case["scale"], dst_row=dst_row)
    assert np.all(_bits(dst)[5] == _bits(sentinel)[5])


@pytest.mark.parametrize("layout", ["nn", "nt"])
def test_special_values(layout):
    """Rows of C holding Inf and NaN, and a scale that takes a normal C row into the float32 subnormal range."""
    plain, scatter = _OPS[layout]
    case = _case(layout, seed=8)
    a = case["a"].at[40, 0].set(jnp.inf).at[41, 0].set(jnp.nan).at[42].multiply(2.0**-100)
    scale = case["scale"].copy()
    scale[40:43] = [0.5, 0.5, 2.0**-30]
    scale[43] = 0.0  # zero scale times an Inf row gives NaN
    a = a.at[43, 0].set(-jnp.inf)
    dst_row = case["dst_row"].copy()
    dst_row[(dst_row >= Q - 13) & (dst_row <= Q - 10)] = -1
    dst_row[40:44] = [Q - 10, Q - 11, Q - 12, Q - 13]
    ref_c = plain(a, case["b"], case["offsets"])
    sentinel = jnp.full((Q, N), -7.0, jnp.bfloat16)
    c, dst = scatter(a, case["b"], case["offsets"], jnp.asarray(dst_row), row_scale=jnp.asarray(scale), dst=sentinel)
    _check(case, c, dst, ref_c, "all", _bits(sentinel), scale, dst_row=dst_row)


def test_negative_zero_rows_become_positive_zero():
    """A zero row of C scatters as +0.0 (with and without a scale), like a gather-sum over K >= 2 slots."""
    case = _case("nn", seed=3)
    # Rows 0..7 of C are exactly +0.0 (the MFMA accumulates from +0.0); a negative scale makes them -0.0.
    a = case["a"].at[:8].set(0)
    scale = jnp.full((M,), -1.0, jnp.float32)
    dst_row = np.where(case["dst_row"] < 8, -1, case["dst_row"])
    dst_row[:8] = np.arange(8)
    args = (a, case["b"], case["offsets"], jnp.asarray(dst_row))
    # A -7.0 sentinel dst, so +0.0 bits in rows 0..7 can only come from the scatter.
    sentinel = jnp.full((Q, N), -7.0, jnp.bfloat16)
    for kw in ({"row_scale": scale}, {}):
        _, dst = grouped_gemm_bf16_nn_scatter(*args, dst=sentinel, **kw)
        assert np.all(_bits(dst)[:8] == 0)


@pytest.mark.parametrize("layout", ["nn", "nt"])
def test_repeat_launch_is_bitwise_stable(layout):
    _, scatter = _OPS[layout]
    case = _case(layout, seed=9)
    f = jax.jit(lambda a, b, o, d, s: scatter(a, b, o, d, row_scale=s, dst_rows=Q, store_c="unscattered"))
    args = (case["a"], case["b"], case["offsets"], jnp.asarray(case["dst_row"]), jnp.asarray(case["scale"]))
    c0, d0 = (_bits(x) for x in f(*args))
    for _ in range(20):
        c, d = f(*args)
        # Only the defined rows of C: the scattered ones are undefined under "unscattered".
        keep = (np.arange(M) < case["total"]) & (case["dst_row"] < 0)
        np.testing.assert_array_equal(_bits(c)[keep], c0[keep])
        np.testing.assert_array_equal(_bits(d), d0)


@pytest.mark.parametrize("layout", ["nn", "nt"])
def test_no_gradient(layout):
    _, scatter = _OPS[layout]
    case = _case(layout, seed=10)

    def loss(a):
        _, dst = scatter(a, case["b"], case["offsets"], jnp.asarray(case["dst_row"]), dst_rows=Q)
        return dst.astype(jnp.float32).sum()

    with pytest.raises(NotImplementedError):
        jax.grad(loss)(case["a"])


def test_top_k_combine():
    """A top-2 combine: tokens with one kept slot are scattered by the kernel, the rest gather-summed into the same
    dst from the unscattered rows of C; the result equals the same combine run on the plain kernel's C."""
    rng = np.random.default_rng(11)
    tokens, k_slots, g = 600, 2, 4
    slot_expert = np.stack([rng.permutation(g)[:k_slots] for _ in range(tokens)])  # distinct experts per token
    kept = rng.random((tokens, k_slots)) > 0.3
    kept[~kept.any(axis=1), 0] = True
    tok, slot = np.nonzero(kept)
    order = np.argsort(slot_expert[tok, slot], kind="stable")
    tok, slot = tok[order], slot[order]
    sizes = np.bincount(slot_expert[tok, slot], minlength=g)
    m = 1280
    assert tok.size <= m
    offsets = jnp.asarray(np.concatenate([[0], np.cumsum(sizes)]), jnp.int32)
    weight = rng.uniform(0.1, 1.0, size=(tokens, k_slots)).astype(np.float32)
    row_scale = np.zeros((m,), np.float32)
    row_scale[: tok.size] = weight[tok, slot]
    single = kept.sum(axis=1) == 1
    dst_row = np.full((m,), -1, np.int32)
    dst_row[: tok.size] = np.where(single[tok], tok, -1)
    a = jnp.asarray(rng.standard_normal((m, K)), jnp.bfloat16)
    b = jnp.asarray(rng.standard_normal((g, K, N)) / 16, jnp.bfloat16)

    multi_rows = np.nonzero(~single[tok])[0]

    def gather_sum(c, dst):
        v = c[multi_rows].astype(jnp.float32) * jnp.asarray(row_scale[multi_rows])[:, None]
        summed = jax.ops.segment_sum(v, jnp.asarray(tok[multi_rows]), num_segments=tokens)
        has = np.zeros((tokens,), bool)
        has[tok[multi_rows]] = True
        return jnp.where(jnp.asarray(has)[:, None], summed.astype(jnp.bfloat16), dst)

    c, dst = grouped_gemm_bf16_nn_scatter(
        a, b, offsets, jnp.asarray(dst_row), row_scale=jnp.asarray(row_scale), dst_rows=tokens, store_c="unscattered"
    )
    got = gather_sum(c, dst)
    dst_scattered = dst

    ref_c = grouped_gemm_bf16_nn(a, b, offsets)
    want = np.zeros((tokens, N), jnp.bfloat16)
    rows = np.nonzero(single[tok])[0]
    want[tok[rows]] = _expected_dst(np.asarray(ref_c)[rows], row_scale[rows])
    # Before the combine: multi-slot tokens' rows are still 0 in the fresh dst, so a stray scatter shows here.
    _assert_bits(dst_scattered, want)
    want = gather_sum(ref_c, jnp.asarray(want))
    _assert_bits(got, want)
