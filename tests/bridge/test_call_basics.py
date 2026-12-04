# Copyright 2025 The jax-flydsl Authors. Licensed under the Apache License 2.0.
"""Bridge basics: inputs, eager/jit parity, and multiple outputs.

Uses the canonical vec_add/mul launchers from examples/ (not inline copies) plus
the tiny two-output launcher from tests/_launchers.py.

Run from the repo root:
    pytest tests/bridge/test_call_basics.py -v
    python3 -m tests.bridge.test_call_basics
"""

import pytest

pytest.importorskip("flydsl", reason="requires the FlyDSL compiler wheel")

import jax
import jax.numpy as jnp
import numpy as np

from examples.vec_add import vec_add
from examples.mul import mul
from tests._launchers import two_out, _unwrap


def test_vec_add_eager():
    a = jnp.ones(256, dtype=jnp.float32)
    b = jnp.ones(256, dtype=jnp.float32) * 2.0
    c = _unwrap(vec_add(a, b))
    assert jnp.allclose(c, a + b)


def test_mul_eager():
    a = jnp.arange(256, dtype=jnp.float32)
    b = jnp.arange(256, dtype=jnp.float32) * 2.0
    c = _unwrap(mul(a, b))
    assert jnp.allclose(c, a * b)


def test_eager_jit_parity():
    """Eager flydsl_call and jax.jit-wrapped flydsl_call agree bit-for-bit."""
    a = jnp.arange(1024, dtype=jnp.float32)
    b = jnp.arange(1024, dtype=jnp.float32) * 3.0 - 7.0
    eager = _unwrap(vec_add(a, b))
    jitted = _unwrap(jax.jit(vec_add)(a, b))
    eager.block_until_ready()
    jitted.block_until_ready()
    np.testing.assert_array_equal(np.asarray(eager), np.asarray(jitted))


def test_multiple_outputs():
    """out_shape as a list returns a list of arrays (two-output kernel)."""
    a = jnp.arange(512, dtype=jnp.float32)
    outs = jax.jit(two_out)(a)
    assert isinstance(outs, (list, tuple)) and len(outs) == 2
    c, d = outs
    c.block_until_ready()
    d.block_until_ready()
    assert jnp.allclose(c, a + 1.0)
    assert jnp.allclose(d, a * 2.0)


if __name__ == "__main__":
    test_vec_add_eager()
    print("  vec_add eager: PASSED")
    test_mul_eager()
    print("  mul eager: PASSED")
    test_eager_jit_parity()
    print("  eager/jit parity (covers the jit path): PASSED")
    test_multiple_outputs()
    print("  multiple outputs: PASSED")
