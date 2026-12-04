# Copyright 2025 The jax-flydsl Authors. Licensed under the Apache License 2.0.
"""Multi-GPU sharding tests for FlyDSL kernels.

Covers both JAX sharding paths on the jax-flydsl bridge:

  * shard_map (manual SPMD): data-parallel + a psum collective
  * jax.jit + custom_partitioning (automatic / Shardy): elementwise + reduction
  * a mesh-size sweep (1, 2, 4, 8 ... up to available devices)
  * single-GPU regression
  * a shape change whose launcher scalar follows it

Same-shape/different-scalar slot reuse is covered in test_dynamic.py, where the
shape is held fixed so the scalar is actually isolated.

Tests scale to the visible device count; collective-count checks use the shared
`multi_gpu` marker (skip if < 2 devices).

Run:  pytest tests/bridge/test_sharding.py -v   |   python3 -m tests.bridge.test_sharding
"""

import inspect

import numpy as np
import pytest

pytest.importorskip("flydsl", reason="requires the FlyDSL compiler wheel")

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

import flydsl.compiler as flyc
import flydsl.expr as fx
from jax_flydsl.kernels import buffer_ops
from flydsl.expr.typing import T

from jax_flydsl import flydsl_call
from examples.vec_add import vec_add
from examples.mul import mul

try:  # promoted to jax.shard_map in v0.8.0
    from jax import shard_map
except ImportError:  # older JAX
    from jax.experimental.shard_map import shard_map  # type: ignore

from jax.experimental.custom_partitioning import custom_partitioning

_AXIS = "x"
_N_DEV = jax.device_count()

# check_rep was renamed check_vma across JAX versions; flydsl_call is opaque so
# we disable the replication inference check in both naming schemes.
_NO_REP_CHECK = (
    {"check_vma": False}
    if "check_vma" in inspect.signature(shard_map).parameters
    else {"check_rep": False}
)


def _mesh(n):
    return Mesh(np.asarray(jax.devices()[:n]), (_AXIS,))


def _hlo_count(fn, *args, needle):
    txt = fn.lower(*args).compile().as_text()
    return txt.count(needle + "-start") or txt.count(needle)


# ---------------------------------------------------------------------------
# shard_map (manual SPMD)
# ---------------------------------------------------------------------------
def test_shard_map_data_parallel():
    """Elementwise vec_add sharded across all devices; no collective needed."""
    mesh = _mesh(_N_DEV)
    N = _N_DEV * 1024
    a = jnp.arange(N, dtype=jnp.float32)
    b = jnp.ones(N, dtype=jnp.float32)
    f = shard_map(vec_add, mesh=mesh, in_specs=(P(_AXIS), P(_AXIS)),
                  out_specs=P(_AXIS), **_NO_REP_CHECK)
    out = jax.jit(f)(a, b)
    out.block_until_ready()
    assert jnp.allclose(out, a + b)


@pytest.mark.skipif(
    "check_vma" not in inspect.signature(shard_map).parameters,
    reason="the vma check arrived with check_vma in JAX 0.8",
)
def test_grad_through_shard_map_with_vma_check():
    """shard_map's default keeps the vma check on, so the custom_vjp backward must type-check.

    The abstract eval has to carry the manual-axis mark onto the outputs; without it, grad
    through a bridged op fails with "Custom VJP bwd rule must produce an output with the same
    type". Every other test here turns the check off, which hides it.
    """
    mesh = _mesh(_N_DEV)
    N = _N_DEV * 1024
    a = jnp.arange(N, dtype=jnp.float32)
    b = jnp.ones(N, dtype=jnp.float32)
    f = shard_map(vec_add, mesh=mesh, in_specs=(P(_AXIS), P(_AXIS)), out_specs=P(_AXIS))
    ga, gb = jax.jit(jax.grad(lambda x, y: f(x, y).sum(), argnums=(0, 1)))(a, b)
    assert jnp.all(ga == 1.0) and jnp.all(gb == 1.0)


def test_shard_map_collective_dot():
    """Distributed dot product: local FlyDSL mul + psum all-reduce."""
    mesh = _mesh(_N_DEV)
    N = _N_DEV * 1024
    rng = np.random.default_rng(0)
    a = jnp.asarray(rng.standard_normal(N), dtype=jnp.float32)
    b = jnp.asarray(rng.standard_normal(N), dtype=jnp.float32)

    def local_dot(a_blk, b_blk):
        return jax.lax.psum(jnp.sum(mul(a_blk, b_blk)), axis_name=_AXIS)

    f = shard_map(local_dot, mesh=mesh, in_specs=(P(_AXIS), P(_AXIS)),
                  out_specs=P(), **_NO_REP_CHECK)
    out = jax.jit(f)(a, b)
    assert np.allclose(float(out), float(jnp.dot(a, b)), rtol=1e-3, atol=1e-2)


# ---------------------------------------------------------------------------
# jax.jit + custom_partitioning (automatic / Shardy)
# ---------------------------------------------------------------------------
def _make_vec_add_cp():
    @custom_partitioning
    def vec_add_cp(a, b):
        return vec_add(a, b)

    def partition(mesh, arg_shapes, result_shape):
        arg_sh = jax.tree.map(lambda x: x.sharding, arg_shapes)
        return mesh, (lambda a, b: vec_add(a, b)), arg_shapes[0].sharding, arg_sh

    vec_add_cp.def_partition(partition, sharding_rule="i, i -> i")
    return vec_add_cp


def _make_dot_cp():
    @custom_partitioning
    def dot_cp(a, b):
        return jnp.sum(mul(a, b))

    def partition(mesh, arg_shapes, result_shape):
        arg_sh = jax.tree.map(lambda x: x.sharding, arg_shapes)

        def lower_fn(a_blk, b_blk):
            return jax.lax.psum(jnp.sum(mul(a_blk, b_blk)), axis_name=_AXIS)

        return mesh, lower_fn, NamedSharding(mesh, P()), arg_sh

    dot_cp.def_partition(partition, sharding_rule="i, i -> ",
                         reduction_factors=("i",))
    return dot_cp


def test_custom_partitioning_elementwise():
    """vec_add under plain jax.jit via custom_partitioning; no collective."""
    mesh = _mesh(_N_DEV)
    N = _N_DEV * 1024
    sharded = NamedSharding(mesh, P(_AXIS))
    a = jax.device_put(jnp.arange(N, dtype=jnp.float32), sharded)
    b = jax.device_put(jnp.ones(N, dtype=jnp.float32), sharded)

    f = jax.jit(_make_vec_add_cp(), out_shardings=sharded)
    out = f(a, b)
    out.block_until_ready()
    assert jnp.allclose(out, jnp.arange(N, dtype=jnp.float32) + 1.0)


def test_custom_partitioning_reduction():
    """dot under plain jax.jit via custom_partitioning; result correct."""
    mesh = _mesh(_N_DEV)
    N = _N_DEV * 1024
    repl = NamedSharding(mesh, P())
    sharded = NamedSharding(mesh, P(_AXIS))
    rng = np.random.default_rng(1)
    a_h = jnp.asarray(rng.standard_normal(N), dtype=jnp.float32)
    b_h = jnp.asarray(rng.standard_normal(N), dtype=jnp.float32)
    a = jax.device_put(a_h, sharded)
    b = jax.device_put(b_h, sharded)

    f = jax.jit(_make_dot_cp(), out_shardings=repl)
    out = f(a, b)
    assert np.allclose(float(out), float(jnp.dot(a_h, b_h)), rtol=1e-3, atol=1e-2)


@pytest.mark.multi_gpu
def test_custom_partitioning_reduction_inserts_all_reduce():
    """Shardy inserts at least one all-reduce for the sharded reduction.

    XLA may split the logical collective into several HLO ops, so the exact
    count is not asserted.
    """
    mesh = _mesh(_N_DEV)
    N = _N_DEV * 1024
    repl = NamedSharding(mesh, P())
    sharded = NamedSharding(mesh, P(_AXIS))
    a = jax.device_put(jnp.ones(N, dtype=jnp.float32), sharded)
    b = jax.device_put(jnp.ones(N, dtype=jnp.float32), sharded)

    f = jax.jit(_make_dot_cp(), out_shardings=repl)
    assert _hlo_count(f, a, b, needle="all-reduce") >= 1


@pytest.mark.multi_gpu
def test_custom_partitioning_elementwise_no_collective():
    """Elementwise op must NOT introduce any collective."""
    mesh = _mesh(_N_DEV)
    N = _N_DEV * 1024
    sharded = NamedSharding(mesh, P(_AXIS))
    a = jax.device_put(jnp.arange(N, dtype=jnp.float32), sharded)
    b = jax.device_put(jnp.ones(N, dtype=jnp.float32), sharded)

    f = jax.jit(_make_vec_add_cp(), out_shardings=sharded)
    assert _hlo_count(f, a, b, needle="all-reduce") == 0
    assert _hlo_count(f, a, b, needle="all-gather") == 0


# ---------------------------------------------------------------------------
# Mesh-size sweep
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n_dev", [n for n in (1, 2, 4, 8) if n <= _N_DEV])
def test_mesh_size_sweep(n_dev):
    """vec_add must be correct for every mesh size up to what's available."""
    mesh = _mesh(n_dev)
    N = n_dev * 1024
    a = jnp.arange(N, dtype=jnp.float32)
    b = jnp.ones(N, dtype=jnp.float32) * 3.0
    f = shard_map(vec_add, mesh=mesh, in_specs=(P(_AXIS), P(_AXIS)),
                  out_specs=P(_AXIS), **_NO_REP_CHECK)
    out = jax.jit(f)(a, b)
    assert jnp.allclose(out, a + b)


# ---------------------------------------------------------------------------
# Single-GPU regression
# ---------------------------------------------------------------------------
def test_single_gpu_regression():
    """Plain (unsharded) vec_add still works -- guards the registration change."""
    a = jnp.ones(1024, dtype=jnp.float32)
    b = jnp.ones(1024, dtype=jnp.float32) * 2.0
    out = jax.jit(vec_add)(a, b)
    out.block_until_ready()
    assert jnp.allclose(out, a + b)


# ---------------------------------------------------------------------------
# Scalar-value-change correctness (cache-collision guard)
# ---------------------------------------------------------------------------
_BLOCK = 256


def _vec_add_scalar(a, b):
    """vec_add where the length n is passed as a scalar launcher arg."""

    @flyc.kernel
    def k(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        tid = fx.thread_idx.x + fx.block_idx.x * fx.Int32(_BLOCK)
        ra = buffer_ops.create_buffer_resource(A, max_size=True)
        rb = buffer_ops.create_buffer_resource(B, max_size=True)
        rc = buffer_ops.create_buffer_resource(C, max_size=True)
        x = buffer_ops.buffer_load(ra, tid, vec_width=1, dtype=T.f32)
        y = buffer_ops.buffer_load(rb, tid, vec_width=1, dtype=T.f32)
        buffer_ops.buffer_store(x + y, rc, tid)

    @flyc.jit
    def launcher(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, n: fx.Int32):
        grid_x = (n + _BLOCK - 1) // _BLOCK
        k(A, B, C).launch(grid=(grid_x, 1, 1), block=(_BLOCK, 1, 1))

    N = a.shape[0]
    return flydsl_call(
        a, b,
        kernel=launcher,
        out_shape=jax.ShapeDtypeStruct((N,), jnp.float32),
        scalars={"n": N},
    )


def test_shape_change_with_dependent_scalar():
    """A new shape, whose scalar n follows it, gets its own cache entry."""
    a1 = jnp.arange(1024, dtype=jnp.float32)
    b1 = jnp.ones(1024, dtype=jnp.float32)
    out1 = jax.jit(_vec_add_scalar)(a1, b1)
    out1.block_until_ready()
    assert jnp.allclose(out1, a1 + b1)

    a2 = jnp.arange(2048, dtype=jnp.float32)
    b2 = jnp.ones(2048, dtype=jnp.float32)
    out2 = jax.jit(_vec_add_scalar)(a2, b2)
    out2.block_until_ready()
    assert jnp.allclose(out2, a2 + b2)


if __name__ == "__main__":
    print(f"devices: {_N_DEV}")
    tests = [
        ("shard_map data-parallel", test_shard_map_data_parallel),
        ("shard_map collective dot", test_shard_map_collective_dot),
        ("custom_partitioning elementwise", test_custom_partitioning_elementwise),
        ("custom_partitioning reduction", test_custom_partitioning_reduction),
        ("single-GPU regression", test_single_gpu_regression),
        ("shape change with dependent scalar", test_shape_change_with_dependent_scalar),
    ]
    for name, fn in tests:
        fn()
        print(f"  {name}: PASSED")
    for n in (1, 2, 4, 8):
        if n <= _N_DEV:
            test_mesh_size_sweep(n)
            print(f"  mesh sweep n={n}: PASSED")
    if _N_DEV > 1:
        test_custom_partitioning_reduction_inserts_all_reduce()
        test_custom_partitioning_elementwise_no_collective()
    print("ALL PASSED")
