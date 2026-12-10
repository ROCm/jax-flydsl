# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The jax-flydsl Authors.
"""The layer index grouped_gemm_bf16_wgrad_accum hands the kernel: clamped to [0, L) before the int32 cast.

CPU only: no kernel is built. FlyDSL is still needed because importing jax_flydsl imports it.
"""

import pytest

pytest.importorskip("flydsl", reason="importing jax_flydsl needs the FlyDSL compiler wheel")

import jax
import jax.numpy as jnp
import numpy as np

from jax_flydsl.kernels.grouped_gemm.grouped_gemm_bf16 import check_acc_extent
from jax_flydsl.ops.grouped_gemm_bf16 import _layer_i32

L = 3


@pytest.mark.parametrize(
    "layer,want",
    [(0, 0), (2, 2), (L, L - 1), (-1, 0), (2**40, L - 1), (np.int64(-(2**40)), 0), (np.uint8(1), 1)],
)
def test_python_and_numpy_scalars(layer, want):
    out = _layer_i32("t", layer, L)
    assert out.dtype == jnp.int32 and out.shape == (1,)
    assert int(out[0]) == want


@pytest.mark.parametrize("dtype", [jnp.int8, jnp.uint8, jnp.int16, jnp.uint32])
def test_narrow_dtype_bound_does_not_wrap(dtype):
    """L past the dtype's range: the upper bound must not wrap in the layer's own dtype (uint8 299 -> 43)."""
    big = 300
    for value in (100, 120):
        layer = jnp.asarray(value, dtype)
        assert int(_layer_i32("t", layer, big)[0]) == value
        assert int(jax.jit(lambda i: _layer_i32("t", i, big))(layer)[0]) == value
    top = jnp.asarray(jnp.iinfo(dtype).max, dtype)
    assert int(_layer_i32("t", top, big)[0]) == min(int(jnp.iinfo(dtype).max), big - 1)


def test_jax_scalars_and_tracing():
    assert int(_layer_i32("t", jnp.int32(-5), L)[0]) == 0
    f = jax.jit(lambda i: _layer_i32("t", i, L))
    np.testing.assert_array_equal([int(f(jnp.int32(v))[0]) for v in (-1, 1, 7)], [0, 1, L - 1])


def test_wide_index_does_not_wrap():
    with jax.enable_x64(True):
        out = _layer_i32("t", jnp.int64(2**32 + 1), L)
    assert out.dtype == jnp.int32 and int(out[0]) == L - 1


@pytest.mark.parametrize(
    "layer", [1.0, True, np.bool_(False), jnp.zeros((2,), jnp.int32), jnp.float32(1)], ids=["float", "bool", "npbool", "vector", "jfloat"]
)
def test_rejects_non_integer_scalars(layer):
    with pytest.raises(ValueError, match="layer"):
        _layer_i32("t", layer, L)


def test_accumulator_row_extent():
    check_acc_extent(48, 32, 2560, 256)  # a large real accumulator fits
    with pytest.raises(ValueError, match="32-bit"):
        check_acc_extent(1 << 12, 256, 2048, 256)
