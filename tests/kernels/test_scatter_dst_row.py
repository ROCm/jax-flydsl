# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The jax-flydsl Authors.
"""The scatter ops' host side: the dst_row table handed to the kernel and the argument checks.

CPU only: no kernel is built or run (shapes are traced with jax.eval_shape, with the gfx950 check stubbed out).
FlyDSL is still needed because importing jax_flydsl imports it.
"""

import sys

import pytest

pytest.importorskip("flydsl", reason="importing jax_flydsl needs the FlyDSL compiler wheel")

import jax
import jax.numpy as jnp
import numpy as np

import jax_flydsl.ops.grouped_gemm_bf16  # noqa: F401  (the package re-exports a function under this name)
from jax_flydsl.kernels.grouped_gemm.grouped_gemm_bf16 import _compile_grouped_bf16_scatter
from jax_flydsl.kernels.grouped_gemm.scatter_epilogue import STORE_C_MODES

ops = sys.modules["jax_flydsl.ops.grouped_gemm_bf16"]

M, K, N, G, Q = 1280, 256, 512, 4, 1500


def _map(values, dtype=jnp.int32, q=Q):
    d = jnp.asarray(values, dtype)
    return np.asarray(ops._dst_row_i32("t", d, d.shape[0], q))


def test_in_range_rows_pass_through():
    out = ops._dst_row_i32("t", jnp.asarray([0, 5, Q - 1, -1], jnp.int32), 4, Q)
    assert out.dtype == jnp.int32
    np.testing.assert_array_equal(np.asarray(out), [0, 5, Q - 1, -1])


def test_out_of_range_rows_map_to_minus_one():
    row_bytes = 2 * N
    vals = [Q, Q + 1, 2**31 // row_bytes, 2**32 // row_bytes + 3, 2**31 - 1, -5, -(2**31), 7]
    np.testing.assert_array_equal(_map(vals), [-1] * 7 + [7])


def test_wide_index_does_not_wrap():
    with jax.enable_x64(True):
        d = jnp.asarray([2**32 + 5, -(2**32) + 5, 2**40, 2**32 // (2 * N) + 3, 9], jnp.int64)
        out = ops._dst_row_i32("t", d, 5, Q)
    assert out.dtype == jnp.int32
    np.testing.assert_array_equal(np.asarray(out), [-1, -1, -1, -1, 9])


def test_numpy_int64_does_not_wrap():
    d = np.asarray([2**32 + 5, 3], np.int64)
    np.testing.assert_array_equal(np.asarray(ops._dst_row_i32("t", d, 2, Q)), [-1, 3])


@pytest.mark.parametrize("dtype", [jnp.uint8, jnp.int8, jnp.uint16])
def test_narrow_index(dtype):
    top = int(jnp.iinfo(dtype).max)
    # Q past the dtype's range: every non-negative entry is in range.
    np.testing.assert_array_equal(_map([1, top], dtype, q=top + 10), [1, top])
    np.testing.assert_array_equal(_map([1, top], dtype, q=top), [1, -1])


def test_unsigned_index_past_int32():
    np.testing.assert_array_equal(_map([1, Q, 2**31 + 7, 2**32 - 1], jnp.uint32), [1, -1, -1, -1])


def test_traces_under_jit():
    f = jax.jit(lambda d: ops._dst_row_i32("t", d, 3, Q))
    np.testing.assert_array_equal(np.asarray(f(jnp.asarray([3, -2, Q], jnp.int32))), [3, -1, -1])


@pytest.mark.parametrize(
    "dst_row",
    [
        jnp.zeros((M, 2), jnp.int32),
        jnp.zeros((M,), jnp.float32),
        jnp.zeros((M,), jnp.bool_),
        jnp.zeros((M - 1,), jnp.int32),
    ],
    ids=["2d", "float", "bool", "short"],
)
def test_rejects_bad_dst_row(dst_row):
    with pytest.raises(ValueError, match="dst_row"):
        ops._dst_row_i32("t", dst_row, M, Q)


def test_store_c_modes_agree():
    assert ops.SCATTER_STORE_C == STORE_C_MODES


def _args(**kw):
    base = dict(
        name="t",
        total_m=M,
        n=N,
        dst_row=jnp.zeros((M,), jnp.int32),
        row_scale=None,
        dst=None,
        dst_rows=Q,
        store_c="all",
    )
    base.update(kw)
    return ops._scatter_args(**base)


@pytest.mark.parametrize(
    "kw,match",
    [
        ({"store_c": "some"}, "store_c"),
        ({"n": 384}, "multiple of 256"),
        ({"row_scale": jnp.zeros((M - 1,), jnp.float32)}, "row_scale"),
        ({"row_scale": jnp.zeros((M,), jnp.bfloat16)}, "row_scale"),
        ({"dst": jnp.zeros((Q, N), jnp.float32), "dst_rows": None}, "dst must be"),
        ({"dst": jnp.zeros((Q, N + 256), jnp.bfloat16), "dst_rows": None}, "dst must be"),
        ({"dst": jnp.zeros((Q * N,), jnp.bfloat16), "dst_rows": None}, "dst must be"),
        ({"dst": jnp.zeros((Q, N), jnp.bfloat16), "dst_rows": Q + 1}, "does not match"),
        ({"dst_rows": None}, "dst or dst_rows"),
        ({"dst_rows": 0}, "at least one row"),
        ({"dst_rows": 2**31 // (2 * N)}, "2\\*\\*31"),
        ({"dst_row": jnp.zeros((M,), jnp.float32)}, "dst_row"),
    ],
)
def test_rejects_bad_arguments(kw, match):
    with pytest.raises(ValueError, match=match):
        _args(**kw)


def test_dst_rows_must_be_static_int():
    with pytest.raises(TypeError, match="static Python int"):
        _args(dst_rows=float(Q))
    with pytest.raises(TypeError, match="static Python int"):
        jax.jit(lambda q: _args(dst_rows=q))(Q)


def test_dst_rows_accepts_numpy_int():
    assert _args(dst_rows=np.int64(Q))[1] == Q


def test_returns_mapped_table_and_q():
    d = jnp.asarray(np.r_[np.arange(M - 2), Q, -3], jnp.int32)
    out, q = _args(dst_row=d, dst=jnp.zeros((Q, N), jnp.bfloat16), dst_rows=None)
    assert q == Q
    np.testing.assert_array_equal(np.asarray(out)[-3:], [M - 3, -1, -1])


def test_compile_rejects_unsupported_shapes():
    with pytest.raises(ValueError, match="layout"):
        _compile_grouped_bf16_scatter("tn", 8, N, K, G, Q, False, "all")
    with pytest.raises(ValueError, match="256x256"):
        _compile_grouped_bf16_scatter("nn", 8, N, K, G, Q, False, "all", BLOCK_M=128)
    with pytest.raises(ValueError, match="N % 256"):
        _compile_grouped_bf16_scatter("nt", 8, 384, K, G, Q, False, "all")


# The full op, traced only: the gfx950 check is stubbed out and nothing is lowered or launched.

_SHAPES = {"nn": (G, K, N), "nt": (G, N, K)}


@pytest.fixture
def traced_ops(monkeypatch):
    monkeypatch.setattr(ops, "require_gfx950", lambda name: None)
    return {"nn": ops.grouped_gemm_bf16_nn_scatter, "nt": ops.grouped_gemm_bf16_nt_scatter}


def _specs(layout):
    a = jax.ShapeDtypeStruct((M, K), jnp.bfloat16)
    b = jax.ShapeDtypeStruct(_SHAPES[layout], jnp.bfloat16)
    offs = jax.ShapeDtypeStruct((G + 1,), jnp.int32)
    dst_row = jax.ShapeDtypeStruct((M,), jnp.int32)
    return a, b, offs, dst_row


@pytest.mark.parametrize("layout", ["nn", "nt"])
@pytest.mark.parametrize("store_c", STORE_C_MODES)
def test_output_shapes(traced_ops, layout, store_c):
    op = traced_ops[layout]
    c, dst = jax.eval_shape(lambda a, b, o, d: op(a, b, o, d, dst_rows=Q, store_c=store_c), *_specs(layout))
    assert dst.shape == (Q, N) and dst.dtype == jnp.bfloat16
    if store_c == "none":
        assert c is None
    else:
        assert c.shape == (M, N) and c.dtype == jnp.bfloat16


@pytest.mark.parametrize("layout", ["nn", "nt"])
def test_explicit_dst_is_aliased(traced_ops, layout):
    op = traced_ops[layout]
    a, b, offs, dst_row = _specs(layout)
    dst = jax.ShapeDtypeStruct((Q, N), jnp.bfloat16)
    jaxpr = jax.make_jaxpr(lambda a, b, o, d, x: op(a, b, o, d, dst=x))(a, b, offs, dst_row, dst)
    calls = [e for e in jaxpr.jaxpr.eqns if e.primitive.name == "flydsl_call"]
    assert len(calls) == 1 and dict(calls[0].params["input_output_aliases"]) == {5: 1}


@pytest.mark.parametrize("layout", ["nn", "nt"])
def test_no_gradient(traced_ops, layout):
    op = traced_ops[layout]

    def loss(a, b, o, d):
        c, dst = op(a, b, o, d, dst_rows=Q)
        return c.astype(jnp.float32).sum() + dst.astype(jnp.float32).sum()

    with pytest.raises(NotImplementedError, match="flydsl_call"):
        jax.eval_shape(jax.grad(loss), *_specs(layout))


@pytest.mark.parametrize(
    "kw,match",
    [
        ({"a": jax.ShapeDtypeStruct((M, K), jnp.float32)}, "bfloat16"),
        ({"a": jax.ShapeDtypeStruct((M, K + 64), jnp.bfloat16)}, "need a"),
        ({"o": jax.ShapeDtypeStruct((G,), jnp.int32)}, "group_offsets"),
        ({"o": jax.ShapeDtypeStruct((G + 1,), jnp.float32)}, "group_offsets"),
    ],
)
def test_op_rejects_bad_operands(traced_ops, kw, match):
    a, b, o, d = _specs("nn")
    args = {"a": a, "b": b, "o": o, "d": d, **kw}
    with pytest.raises(ValueError, match=match):
        jax.eval_shape(
            lambda a, b, o, d: traced_ops["nn"](a, b, o, d, dst_rows=Q), args["a"], args["b"], args["o"], args["d"]
        )


def test_op_rejects_short_k(traced_ops):
    a = jax.ShapeDtypeStruct((M, 64), jnp.bfloat16)
    b = jax.ShapeDtypeStruct((G, 64, N), jnp.bfloat16)
    _, _, o, d = _specs("nn")
    with pytest.raises(ValueError, match="K=64"):
        jax.eval_shape(lambda a, b, o, d: traced_ops["nn"](a, b, o, d, dst_rows=Q), a, b, o, d)
