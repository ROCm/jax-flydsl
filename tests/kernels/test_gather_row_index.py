# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The jax-flydsl Authors.
"""The gather index the grouped bf16 ops hand the kernel: out-of-range rows map to R before the int32 cast.

CPU only: no kernel is built. FlyDSL is still needed because importing jax_flydsl imports it.
"""

import pytest

pytest.importorskip("flydsl", reason="importing jax_flydsl needs the FlyDSL compiler wheel")

import jax
import jax.numpy as jnp
import numpy as np

from jax_flydsl.ops.grouped_gemm_bf16 import _row_index_i32

R, K = 700, 256


def _src(r=R, k=K):
    return jnp.zeros((r, k), jnp.bfloat16)


def test_in_range_rows_pass_through():
    idx = jnp.asarray([0, 5, R - 1, 3], jnp.int32)
    out = _row_index_i32("t", idx, _src())
    assert out.dtype == jnp.int32
    np.testing.assert_array_equal(np.asarray(out), [0, 5, R - 1, 3])


def test_out_of_range_rows_map_to_r():
    idx = jnp.asarray([-1, R, R + 5, 2**30, -(2**31)], jnp.int32)
    np.testing.assert_array_equal(np.asarray(_row_index_i32("t", idx, _src())), [R] * 5)


def test_wide_index_does_not_wrap():
    with jax.enable_x64(True):
        idx = jnp.asarray([2**32 + 5, -(2**32) + 5, 2**40, 7], jnp.int64)
        out = _row_index_i32("t", idx, _src())
    assert out.dtype == jnp.int32
    np.testing.assert_array_equal(np.asarray(out), [R, R, R, 7])


def test_narrow_and_unsigned_index():
    np.testing.assert_array_equal(
        np.asarray(_row_index_i32("t", jnp.asarray([1, 200, 255], jnp.uint8), _src(r=200))), [1, 200, 200]
    )


def test_traces_under_jit():
    f = jax.jit(lambda i, s: _row_index_i32("t", i, s))
    np.testing.assert_array_equal(np.asarray(f(jnp.asarray([3, -2, R], jnp.int32), _src())), [3, R, R])


@pytest.mark.parametrize(
    "idx",
    [jnp.zeros((4, 2), jnp.int32), jnp.zeros((4,), jnp.float32), jnp.zeros((), jnp.int32)],
    ids=["2d", "float", "scalar"],
)
def test_rejects_bad_index(idx):
    with pytest.raises(ValueError, match="row_index"):
        _row_index_i32("t", idx, _src())


def test_rejects_source_too_large_for_i32_offsets():
    with pytest.raises(ValueError, match="too large"):
        _row_index_i32("t", jnp.zeros((4,), jnp.int32), jax.ShapeDtypeStruct((1 << 20, 4096), jnp.bfloat16))
