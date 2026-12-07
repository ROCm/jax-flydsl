# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The jax-flydsl Authors.
"""The grouped bf16 GEMM M tile table: compare_all matches a NumPy reference and lowers without a loop.

CPU only: the table is plain JAX and no kernel is built. FlyDSL is still needed because
importing jax_flydsl imports it.
"""

import zlib

import pytest

pytest.importorskip("flydsl", reason="importing jax_flydsl needs the FlyDSL compiler wheel")

import jax
import jax.numpy as jnp
import numpy as np

from jax_flydsl.ops._ragged import checked_offsets
from jax_flydsl.ops.grouped_gemm_bf16 import BLOCK_M, _m_tile_table

CPU = jax.devices("cpu")[0]


def _upper(total_m, groups):
    # m_tile_upper_bound, which lives in the kernel module.
    return (total_m + BLOCK_M - 1) // BLOCK_M + groups


def _reference(offs, upper):
    """The table in plain NumPy: walk the experts, cutting each into BLOCK_M-row tiles."""
    table = np.zeros((upper, 3), np.int32)
    t = 0
    for g in range(len(offs) - 1):
        for start in range(offs[g], offs[g + 1], BLOCK_M):
            table[t] = (g, start, min(BLOCK_M, offs[g + 1] - start))
            t += 1
    # Tiles past the last live one: the last expert, start 0, no rows.
    table[t:, 0] = len(offs) - 2
    return table.reshape(-1)


def _sizes(rng, kind, g, total):
    if kind == "random":
        cuts = np.sort(rng.integers(0, total + 1, g - 1))
        return np.diff(np.concatenate([[0], cuts, [total]]))
    if kind == "skewed":  # one hot expert, a few small ones, the rest empty
        sizes = np.zeros(g, np.int64)
        hot = rng.integers(0, g)
        small = rng.choice(g, size=min(4, g), replace=False)
        sizes[small] = rng.integers(1, BLOCK_M, size=small.size)
        sizes[hot] += max(total - sizes.sum(), 0)  # a small total must not leave the hot expert negative
        return sizes
    if kind == "empty_edges":  # first and last experts empty, gaps in between
        sizes = rng.integers(0, 3 * BLOCK_M, g)
        sizes[0] = sizes[-1] = 0
        sizes[1::3] = 0
        return sizes
    if kind == "all_empty":
        return np.zeros(g, np.int64)
    if kind == "aligned":
        return np.full(g, BLOCK_M * 2)
    raise AssertionError(kind)


def _table(offs, upper, method="compare_all"):
    with jax.default_device(CPU):
        return np.asarray(jax.jit(lambda o: _m_tile_table(o, upper, method))(jnp.asarray(offs, jnp.int32)))


@pytest.mark.parametrize("kind", ["random", "skewed", "empty_edges", "all_empty", "aligned"])
@pytest.mark.parametrize("g", [1, 8, 64])
def test_matches_reference(kind, g):
    rng = np.random.default_rng(zlib.crc32(f"{kind}-{g}".encode()))  # hash() of a str changes per process
    for _ in range(10):
        total = g * BLOCK_M * 2 if kind == "aligned" else int(rng.integers(1, 64 * BLOCK_M))
        sizes = _sizes(rng, kind, g, total)
        offs = np.concatenate([[0], np.cumsum(sizes)])
        upper = _upper(max(int(offs[-1]), 1), g)
        np.testing.assert_array_equal(_table(offs, upper), _reference(offs, upper), err_msg=f"sizes={sizes.tolist()}")


@pytest.mark.parametrize(
    "raw",
    [
        [-50, 100, 600, 1000],  # negative
        [0, 700, 300, 1000],  # non-monotonic
        [0, 300, 5000, 9000],  # past the rows
        [200, 200, 900, 900],  # rows outside the groups at both ends
    ],
)
def test_checked_offsets_then_table(raw):
    # The ops pass every table through checked_offsets first; compare_all assumes what it guarantees.
    rows = 1000
    with jax.default_device(CPU):
        offs = np.asarray(checked_offsets("test", jnp.asarray(raw, jnp.int32), len(raw) - 1, rows))
    upper = _upper(rows, len(raw) - 1)
    np.testing.assert_array_equal(_table(offs, upper), _reference(offs, upper))
    np.testing.assert_array_equal(_table(offs, upper), _table(offs, upper, method="scan"))


def _whiles(f, x):
    with jax.default_device(CPU):
        return jax.jit(f).lower(x).as_text().count("stablehlo.while")


def test_lowers_without_a_loop():
    offs = jnp.asarray([0, 300, 300, 1000], jnp.int32)
    assert _whiles(lambda o: _m_tile_table(o, 8), offs) == 0
    assert _whiles(lambda o: _m_tile_table(o, 8, "scan"), offs) > 0  # the check can see a loop


def test_inside_layer_scan():
    # A model builds the table once per layer, inside the scan over layers.
    g, rows, layers = 32, 4096, 4
    upper = _upper(rows, g)
    rng = np.random.default_rng(zlib.crc32(b"layer-scan"))
    offs = np.stack([np.concatenate([[0], np.cumsum(_sizes(rng, "random", g, rows))]) for _ in range(layers)])
    offs = jnp.asarray(offs, jnp.int32)

    def run(method):
        return lambda o: jax.lax.scan(lambda c, x: (c, _m_tile_table(x, upper, method)), 0, o)[1]

    assert _whiles(run("compare_all"), offs) == 1  # the layer scan itself
    assert _whiles(run("scan"), offs) > 1
    with jax.default_device(CPU):
        got = np.asarray(jax.jit(run("compare_all"))(offs))
    for layer in range(layers):
        np.testing.assert_array_equal(got[layer], _reference(np.asarray(offs[layer]), upper))
