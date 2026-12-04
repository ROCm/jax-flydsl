# Copyright 2025 The jax-flydsl Authors. Licensed under the Apache License 2.0.
"""Compilation-cache behavior of the bridge.

The MLIR-hash cache dedups repeat lowering of the same kernel/shape across eager
and jit, and a new shape adds a fresh entry. It is the only cache the bridge
keeps; per-call-site data rides in the opaque payload. See test_dynamic for the
scalar case.

Run from the repo root:
    pytest tests/bridge/test_cache.py -v
    python3 -m tests.bridge.test_cache
"""

import pytest

pytest.importorskip("flydsl", reason="requires the FlyDSL compiler wheel")

import jax
import jax.numpy as jnp

from jax_flydsl import flydsl_lib
from examples.vec_add import vec_add
from tests._launchers import _unwrap


def test_compilation_cache_reuse():
    """MLIR-hash cache dedups eager+jit for one shape; a new shape adds an entry."""
    N = 1536  # multiple of vec_add BLOCK(256); distinct from other tests' shapes
    a = jnp.ones(N, dtype=jnp.float32)
    b = jnp.ones(N, dtype=jnp.float32)

    before = len(flydsl_lib._COMPILE_CACHE)
    _unwrap(vec_add(a, b)).block_until_ready()  # eager -> compile + cache
    after_first = len(flydsl_lib._COMPILE_CACHE)
    assert after_first >= before + 1, "first call should compile + cache a kernel"

    _unwrap(jax.jit(vec_add)(a, b)).block_until_ready()  # same MLIR -> cache hit
    assert len(flydsl_lib._COMPILE_CACHE) == after_first, "repeat shape must not recompile"

    M = 2048
    a2 = jnp.ones(M, dtype=jnp.float32)
    b2 = jnp.ones(M, dtype=jnp.float32)
    _unwrap(jax.jit(vec_add)(a2, b2)).block_until_ready()  # new shape -> new entry
    assert len(flydsl_lib._COMPILE_CACHE) > after_first, "new shape should add a cache entry"


if __name__ == "__main__":
    test_compilation_cache_reuse()
    print("  compilation-cache reuse: PASSED")
