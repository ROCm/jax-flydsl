# Copyright 2025 The jax-flydsl Authors. Licensed under the Apache License 2.0.
"""Dynamic behavior: per-shape recompile correctness, and that a same-shape call
with a different runtime scalar gets its own payload without a second compile.

Run from the repo root:
    pytest tests/bridge/test_dynamic.py -v
    python3 -m tests.bridge.test_dynamic
"""

import pytest

pytest.importorskip("flydsl", reason="requires the FlyDSL compiler wheel")

import jax
import jax.numpy as jnp

from jax_flydsl import flydsl_lib
from examples.vec_add import vec_add
from tests._launchers import scale, _unwrap


def test_correct_across_shapes():
    """vec_add stays correct as the shape varies (per-shape recompile)."""
    for n in (256, 512, 1024):
        a = jnp.arange(n, dtype=jnp.float32)
        b = jnp.ones(n, dtype=jnp.float32) * 2.0
        out = _unwrap(jax.jit(vec_add)(a, b))
        out.block_until_ready()
        assert jnp.allclose(out, a + b), f"n={n}"


def test_cache_grows_one_entry_per_shape():
    """Each previously-unseen shape adds exactly one compile-cache entry."""
    for n in (2304, 2560, 2816):  # multiples of 256, distinct from other tests
        a = jnp.ones(n, dtype=jnp.float32)
        b = jnp.ones(n, dtype=jnp.float32)
        before = len(flydsl_lib._COMPILE_CACHE)
        _unwrap(jax.jit(vec_add)(a, b)).block_until_ready()
        after = len(flydsl_lib._COMPILE_CACHE)
        assert after == before + 1, f"n={n}: cache went {before} -> {after}"


def test_runtime_scalars_do_not_share_a_call_site():
    """Same shape, two different alphas, one compile.

    A runtime scalar never reaches the MLIR, so both calls hash identically and
    share the compile. The value rides in the opaque, so they still get
    different results.
    """
    n = 1792
    a = jnp.ones(n, dtype=jnp.float32)
    out_a = jax.jit(lambda x: scale(x, 2.5))(a)
    out_a.block_until_ready()
    compiles = len(flydsl_lib._COMPILE_CACHE)

    out_b = jax.jit(lambda x: scale(x, 3.0))(a)
    out_b.block_until_ready()

    assert jnp.allclose(out_a, a * 2.5)
    assert jnp.allclose(out_b, a * 3.0)
    # Correctness alone would also pass with a recompile per alpha; pin that
    # it does not happen.
    assert len(flydsl_lib._COMPILE_CACHE) == compiles


if __name__ == "__main__":
    test_correct_across_shapes()
    print("  correct across shapes: PASSED")
    test_cache_grows_one_entry_per_shape()
    print("  cache grows per shape: PASSED")
    test_runtime_scalars_do_not_share_a_call_site()
    print("  runtime scalars do not share a call site: PASSED")
