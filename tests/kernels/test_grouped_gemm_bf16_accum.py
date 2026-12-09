# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The jax-flydsl Authors.
"""grouped_gemm_bf16_wgrad_accum: the variable-K wgrad accumulated into a stacked float32 accumulator.

With round_bf16=True every mode must be bit-identical to grouped_gemm_bf16_wgrad followed by the same float32
arithmetic in XLA, so those checks are exact. With round_bf16=False the float32 sum is added unrounded, so it is
compared against a float32 reference with a tolerance instead.
"""

import math
import re

import pytest

pytest.importorskip("flydsl", reason="requires the FlyDSL compiler wheel")

# Integration test: builds a FlyDSL kernel (imports flydsl at build time).
pytestmark = pytest.mark.integration

import jax
import jax.numpy as jnp
import numpy as np
from tests._numerics import max_rel_err

from jax_flydsl.ops.grouped_gemm_bf16 import grouped_gemm_bf16_wgrad, grouped_gemm_bf16_wgrad_accum

L = 3
G = 4
OUT_M = 256
OUT_N = 512  # two 256-column halves when split
# Crosses a 64-row K tile, holds an empty group, and none is tile-aligned.
SIZES = [300, 77, 0, 135]


def _offsets(sizes):
    return jnp.asarray(np.concatenate([[0], np.cumsum(sizes)]), jnp.int32)


def _problem(rng, out_m=OUT_M, out_n=OUT_N, sizes=SIZES, num_layers=L):
    offs = _offsets(sizes)
    m = int(offs[-1])
    a = jnp.asarray(rng.standard_normal((m, out_m)) / 4, jnp.bfloat16)
    b = jnp.asarray(rng.standard_normal((m, out_n)) / 4, jnp.bfloat16)
    acc = jnp.asarray(rng.standard_normal((num_layers, len(sizes), out_m, out_n)), jnp.float32)
    return a, b, offs, acc


def _split(x):
    h = x.shape[-1] // 2
    return x[..., :h], x[..., h:]


def _bits(x):
    return np.asarray(x).view(np.uint32 if x.dtype == jnp.float32 else np.uint16)


def _dw(a, b, offs, group_sizes=None):
    return grouped_gemm_bf16_wgrad(a, b, offs, group_sizes).astype(jnp.float32)


def _dw_f32(a, b, offs, sizes):
    """float32 reference for the unrounded sum."""
    a32, b32 = np.asarray(a, np.float32), np.asarray(b, np.float32)
    out = []
    for g, n in enumerate(sizes):
        s = int(offs[g])
        out.append(a32[s : s + n].T @ b32[s : s + n])
    return np.stack(out)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.mark.parametrize("split", [False, True], ids=["one", "halves"])
@pytest.mark.parametrize("mode", ["init", "accum"])
def test_in_place_modes_are_bit_exact(rng, mode, split):
    a, b, offs, acc = _problem(rng)
    layer = 1
    dw = _dw(a, b, offs)
    want = acc.at[layer].set(dw if mode == "init" else acc[layer] + dw)
    got = jax.jit(
        lambda acc, layer: grouped_gemm_bf16_wgrad_accum(
            a, b, offs, _split(acc) if split else acc, layer, mode=mode, round_bf16=True
        )
    )(acc, jnp.int32(layer))
    if split:
        got = jnp.concatenate(got, axis=-1)
    assert got.shape == acc.shape and got.dtype == jnp.float32
    np.testing.assert_array_equal(_bits(got), _bits(want))


@pytest.mark.parametrize("split", [False, True], ids=["one", "halves"])
def test_final_is_bit_exact_and_leaves_acc(rng, split):
    a, b, offs, acc = _problem(rng)
    before = jnp.copy(acc)  # a device copy: np.asarray(acc) would cache a host copy that later reads return
    layer = 2
    want = (acc[layer] + _dw(a, b, offs)).astype(jnp.bfloat16)
    parts = _split(acc) if split else acc
    got = jax.jit(lambda p: grouped_gemm_bf16_wgrad_accum(a, b, offs, p, layer, mode="final", round_bf16=True))(parts)
    assert got.shape == (G, OUT_M, OUT_N) and got.dtype == jnp.bfloat16
    np.testing.assert_array_equal(_bits(got), _bits(want))
    assert bool(jnp.array_equal(acc, before))


def test_unrounded_matches_float32_reference(rng):
    a, b, offs, acc = _problem(rng)
    want = np.asarray(acc[0]) + _dw_f32(a, b, offs, SIZES)
    got = grouped_gemm_bf16_wgrad_accum(a, b, offs, acc, 0, round_bf16=False)
    np.testing.assert_array_equal(_bits(got[1:]), _bits(acc[1:]))
    # Only the order of the float32 sums differs from the reference.
    assert max_rel_err(got[0], want) < 1e-5
    # And it is not the rounded result.
    rounded = grouped_gemm_bf16_wgrad_accum(a, b, offs, acc, 0, round_bf16=True)
    assert not np.array_equal(_bits(got[0]), _bits(rounded[0]))


def test_final_unrounded_matches_float32_reference(rng):
    a, b, offs, acc = _problem(rng)
    want = (np.asarray(acc[1]) + _dw_f32(a, b, offs, SIZES)).astype(jnp.bfloat16)
    got = grouped_gemm_bf16_wgrad_accum(a, b, offs, acc, 1, mode="final", round_bf16=False)
    assert got.dtype == jnp.bfloat16
    assert max_rel_err(got, np.asarray(want, np.float32)) < 8e-3


def test_scan_over_layers_accumulates_in_place(rng):
    """The accumulator carried through a scan, one layer per iteration, as a layer scan's backward carries it."""
    a, b, offs, acc = _problem(rng)
    scale = jnp.asarray([1.0, -2.0, 0.5], jnp.bfloat16)

    def body(parts, xs):
        i, s = xs
        return grouped_gemm_bf16_wgrad_accum(a, b * s, offs, parts, i, round_bf16=True), None

    got, _ = jax.jit(lambda acc: jax.lax.scan(body, _split(acc), (jnp.arange(L, dtype=jnp.int32), scale)))(acc)
    got = jnp.concatenate(got, axis=-1)
    want = jnp.stack([acc[i] + _dw(a, b * scale[i], offs) for i in range(L)])
    np.testing.assert_array_equal(_bits(got), _bits(want))


def test_donated_accumulator_is_updated_in_place(rng):
    a, b, offs, acc = _problem(rng)
    want = acc.at[0].add(_dw(a, b, offs))
    f = jax.jit(lambda acc: grouped_gemm_bf16_wgrad_accum(a, b, offs, acc, 0, round_bf16=True), donate_argnums=0)
    got = f(acc)
    assert acc.is_deleted()
    np.testing.assert_array_equal(_bits(got), _bits(want))


@pytest.mark.parametrize("where", ["step", "scan"])
def test_donated_accumulator_is_not_copied(rng, where):
    """No accumulator-sized copy in the compiled HLO: the alias holds through jit donation and a scan carry."""
    a, b, offs, acc = _problem(rng)

    def step(acc, a, b, o):
        return grouped_gemm_bf16_wgrad_accum(a, b, o, acc, 1, round_bf16=True)

    def scan(acc, a, b, o):
        def body(acc, i):
            return grouped_gemm_bf16_wgrad_accum(a, b, o, acc, i, round_bf16=True), None

        return jax.lax.scan(body, acc, jnp.arange(L, dtype=jnp.int32))[0]

    f = jax.jit({"step": step, "scan": scan}[where], donate_argnums=0)
    hlo = f.lower(acc, a, b, offs).compile().as_text()
    sizes = {acc.size, acc.size // L}  # the accumulator or one layer, in any layout
    copies = [
        ln for ln in hlo.splitlines()
        if (m := re.search(r"= f32\[([0-9,]+)\]\{[^}]*\} copy\(", ln)) and math.prod(map(int, m[1].split(","))) in sizes
    ]
    assert not copies, copies


@pytest.mark.parametrize("call", ["jit", "eager"])
def test_undonated_accumulator_is_left_unchanged(rng, call):
    """Without donation XLA copies the accumulator, so the caller's array keeps its values."""
    a, b, offs, acc = _problem(rng)
    before = jnp.copy(acc)  # a device copy: np.asarray(acc) would cache a host copy that later reads return
    want = acc.at[1].add(_dw(a, b, offs))
    fn = lambda acc: grouped_gemm_bf16_wgrad_accum(a, b, offs, acc, 1, round_bf16=True)  # noqa: E731
    got = jax.jit(fn)(acc) if call == "jit" else fn(acc)
    assert not acc.is_deleted()
    assert bool(jnp.array_equal(acc, before))
    np.testing.assert_array_equal(_bits(got), _bits(want))


@pytest.mark.parametrize("layer,expect", [(L + 5, L - 1), (-1, 0), (np.iinfo(np.int32).max, L - 1)], ids=["past", "neg", "i32max"])
def test_layer_is_clamped(rng, layer, expect):
    a, b, offs, acc = _problem(rng)
    want = acc.at[expect].add(_dw(a, b, offs))
    for lay in (layer, jnp.int32(layer)):
        got = grouped_gemm_bf16_wgrad_accum(a, b, offs, acc, lay, round_bf16=True)
        np.testing.assert_array_equal(_bits(got), _bits(want))


def test_traced_layer_is_clamped(rng):
    a, b, offs, acc = _problem(rng)
    f = jax.jit(lambda acc, i: grouped_gemm_bf16_wgrad_accum(a, b, offs, acc, i, round_bf16=True))
    dw = _dw(a, b, offs)
    for layer, expect in ((-7, 0), (1, 1), (L, L - 1)):
        np.testing.assert_array_equal(_bits(f(acc, jnp.int32(layer))), _bits(acc.at[expect].add(dw)))


def test_wide_layer_does_not_wrap(rng):
    """An int64 layer past 2**32 clamps to the last layer; truncating it to int32 would pick layer 1."""
    a, b, offs, acc = _problem(rng)
    want = acc.at[L - 1].add(_dw(a, b, offs))
    with jax.enable_x64(True):
        for layer in (2**32 + 1, jnp.int64(2**32 + 1)):
            got = grouped_gemm_bf16_wgrad_accum(a, b, offs, acc, layer, round_bf16=True)
            np.testing.assert_array_equal(_bits(got), _bits(want))


def test_ragged_output_tile(rng):
    """OUT_M and OUT_N off the 256 tile: the over-launched rows and columns are dropped, not written."""
    a, b, offs, acc = _problem(rng, out_m=192, out_n=320)
    got = grouped_gemm_bf16_wgrad_accum(a, b, offs, acc, 1, round_bf16=True)
    np.testing.assert_array_equal(_bits(got), _bits(acc.at[1].add(_dw(a, b, offs))))


@pytest.mark.parametrize(
    "sizes",
    [[500], [1, 2, 3, 0, 1], [0, 0, 0, 0], [256, 64, 128, 0], [0, 300, 0, 200, 0]],
    ids=["single", "tiny", "all_empty", "aligned", "empty_ends"],
)
def test_group_layouts(rng, sizes):
    """Layouts the ragged K loop has to get right; every other layer must be left bitwise intact."""
    a, b, offs, acc = _problem(rng, sizes=sizes)
    want = acc.at[2].add(_dw(a, b, offs))
    got = grouped_gemm_bf16_wgrad_accum(a, b, offs, acc, 2, round_bf16=True)
    np.testing.assert_array_equal(_bits(got), _bits(want))


@pytest.mark.parametrize("groups", [64, 65, 96, 128])
def test_more_groups_than_a_wave(rng, groups):
    """Past 64 groups the dispatch order is not ranked; each group must be added exactly once."""
    sizes = rng.integers(0, 160, groups).tolist()
    a, b, offs, acc = _problem(rng, out_m=128, out_n=256, sizes=sizes, num_layers=2)
    got = grouped_gemm_bf16_wgrad_accum(a, b, offs, acc, 1, round_bf16=True)
    np.testing.assert_array_equal(_bits(got), _bits(acc.at[1].add(_dw(a, b, offs))))
    want = np.asarray(acc[1]) + _dw_f32(a, b, offs, sizes)
    assert max_rel_err(got[1], want) < 8e-3


def test_group_sizes_below_spans_skip_the_padding(rng):
    """group_sizes < the spans: the padding rows of each span hold NaN and must not be read."""
    a, b, offs, acc = _problem(rng)
    valid = [max(0, s - 40) for s in SIZES]
    pad = np.zeros(a.shape[0], bool)
    for g, n in enumerate(valid):
        pad[int(offs[g]) + n : int(offs[g + 1])] = True
    a = jnp.where(jnp.asarray(pad)[:, None], jnp.nan, a).astype(jnp.bfloat16)
    b = jnp.where(jnp.asarray(pad)[:, None], jnp.nan, b).astype(jnp.bfloat16)
    gs = jnp.asarray(valid, jnp.int32)
    got = grouped_gemm_bf16_wgrad_accum(a, b, offs, acc, 0, round_bf16=True, group_sizes=gs)
    want = acc.at[0].add(_dw(a, b, offs, gs))
    assert np.isfinite(np.asarray(got)).all()
    np.testing.assert_array_equal(_bits(got), _bits(want))


def test_group_sizes_above_spans_are_clipped(rng):
    a, b, offs, acc = _problem(rng)
    gs = jnp.asarray([s + 100 for s in SIZES], jnp.int32)
    got = grouped_gemm_bf16_wgrad_accum(a, b, offs, acc, 0, round_bf16=True, group_sizes=gs)
    np.testing.assert_array_equal(_bits(got), _bits(acc.at[0].add(_dw(a, b, offs))))


def test_offsets_past_the_rows_are_clamped(rng):
    """Offsets past the rows clamp exactly as grouped_gemm_bf16_wgrad clamps them."""
    a, b, offs, acc = _problem(rng)
    bad = offs.at[-1].set(offs[-1] + 1000).at[2].set(offs[2] + 5000)
    got = grouped_gemm_bf16_wgrad_accum(a, b, bad, acc, 0, round_bf16=True)
    np.testing.assert_array_equal(_bits(got), _bits(acc.at[0].add(_dw(a, b, bad))))


def test_repeat_calls_are_bitwise_identical(rng):
    """A long K loop (tens of 64-row steps per group), run 20 times: every result identical."""
    a, b, offs, acc = _problem(rng, sizes=[4096, 3000, 0, 2500])
    f = jax.jit(lambda a, b, acc: grouped_gemm_bf16_wgrad_accum(a, b, offs, acc, 1, round_bf16=True))
    first = _bits(f(a, b, acc)).copy()
    np.testing.assert_array_equal(first, _bits(acc.at[1].add(_dw(a, b, offs))))
    for i in range(19):
        np.testing.assert_array_equal(_bits(f(a, b, acc)), first, err_msg=f"call {i + 2}")


def test_rejects_bad_arguments(rng):
    a, b, offs, acc = _problem(rng)
    call = lambda acc, layer=0, **kw: grouped_gemm_bf16_wgrad_accum(a, b, offs, acc, layer, round_bf16=True, **kw)  # noqa: E731
    with pytest.raises(ValueError, match="float32"):
        call(acc.astype(jnp.bfloat16))
    with pytest.raises(ValueError, match="float32"):
        call(acc[:, :, :, :256])  # wrong OUT_N
    with pytest.raises(ValueError, match="float32"):
        call(acc[:, :2])  # wrong G
    with pytest.raises(ValueError, match="float32"):
        call(acc[:0])  # L == 0
    with pytest.raises(ValueError, match="float32"):
        call(acc[0])  # no layer axis
    with pytest.raises(ValueError, match="mode"):
        call(acc, mode="add")
    with pytest.raises(ValueError, match="layer"):
        call(acc, layer=1.0)
    with pytest.raises(ValueError, match="layer"):
        call(acc, layer=jnp.asarray([0, 1], jnp.int32))
    with pytest.raises(ValueError, match="layer"):
        call(acc, layer=True)
    with pytest.raises(TypeError):
        grouped_gemm_bf16_wgrad_accum(a, b, offs, acc, 0)  # round_bf16 has no default
    a2, b2, offs2, acc2 = _problem(rng, out_n=384)
    with pytest.raises(ValueError, match="multiple of 256"):
        grouped_gemm_bf16_wgrad_accum(a2, b2, offs2, _split(acc2), 0, round_bf16=True)


@pytest.mark.parametrize("split", [False, True], ids=["one", "halves"])
@pytest.mark.parametrize("mode", ["init", "accum", "final"])
def test_gathered_a_is_bit_exact(rng, mode, split):
    """a_row_index: the A rows read through the index, bitwise equal to gathering first (zeros out of range)."""
    a, b, offs, acc = _problem(rng)
    m, r = a.shape[0], 400
    src = jnp.asarray(rng.standard_normal((r, OUT_M)) / 4, jnp.bfloat16)
    idx = rng.integers(0, r, m).astype(np.int32)
    bad = rng.random(m) < 0.05
    idx[bad] = rng.choice(np.array([-1, r, 2**30], np.int32), int(bad.sum()))
    idx = jnp.asarray(idx)
    valid = (idx >= 0) & (idx < r)
    rows = jnp.where(valid[:, None], jnp.take(src, jnp.clip(idx, 0, r - 1), axis=0), 0).astype(jnp.bfloat16)
    layer = 1
    dw = _dw(rows, b, offs)
    parts = _split(acc) if split else acc
    got = jax.jit(
        lambda p, i: grouped_gemm_bf16_wgrad_accum(
            src, b, offs, p, layer, mode=mode, round_bf16=True, a_row_index=i
        )
    )(parts, idx)
    if mode == "final":
        np.testing.assert_array_equal(_bits(got), _bits((acc[layer] + dw).astype(jnp.bfloat16)))
        return
    if split:
        got = jnp.concatenate(got, axis=-1)
    want = acc.at[layer].set(dw if mode == "init" else acc[layer] + dw)
    np.testing.assert_array_equal(_bits(got), _bits(want))


@pytest.mark.slow
def test_accumulator_past_4_gib(rng):
    """A 4.6 GB accumulator whose last layer starts at byte 2**32: a 32-bit byte offset would wrap it onto layer 0."""
    num_layers, g, out_m, out_n = 17, 4, 2048, 8192
    assert (num_layers - 1) * g * out_m * out_n * 4 == 1 << 32
    sizes = [64, 0, 100, 37]
    a, b, offs, _ = _problem(rng, out_m=out_m, out_n=out_n, sizes=sizes, num_layers=1)
    acc = jnp.zeros((num_layers, g, out_m, out_n), jnp.float32)
    dw = _dw(a, b, offs)
    f = jax.jit(
        lambda acc: grouped_gemm_bf16_wgrad_accum(a, b, offs, acc, num_layers - 1, round_bf16=True), donate_argnums=0
    )
    got = f(acc)
    assert bool(jnp.array_equal(got[num_layers - 1], dw))
    assert not bool(jnp.any(got[: num_layers - 1]))
