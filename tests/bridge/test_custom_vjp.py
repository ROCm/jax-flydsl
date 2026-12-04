# Copyright 2025 The jax-flydsl Authors. Licensed under the Apache License 2.0.
"""``custom_vjp`` over a bridged kernel: gradients reach the operands intact.

Uses the ``examples/`` kernels rather than a production one, so what is under
test is the differentiation wiring around ``flydsl_call`` and not the numerics
of any particular kernel.
"""

import pytest

pytest.importorskip("flydsl", reason="requires the FlyDSL compiler wheel")

import jax
import jax.numpy as jnp

from examples.vec_add import vec_add, _vec_add_impl
from examples.mul import mul
from examples.relu import relu


N = 256  # must be a multiple of examples.vec_add.BLOCK


def test_add_grad_is_ones():
    a = jnp.arange(N, dtype=jnp.float32)
    b = jnp.ones(N, dtype=jnp.float32) * 2.0
    ga, gb = jax.grad(lambda x, y: jnp.sum(vec_add(x, y)), argnums=(0, 1))(a, b)
    assert jnp.all(ga == 1.0)
    assert jnp.all(gb == 1.0)


def test_add_vjp_passes_cotangent_through():
    """A non-uniform cotangent must reach both operands unchanged."""
    a = jnp.arange(N, dtype=jnp.float32)
    b = jnp.ones(N, dtype=jnp.float32)
    ct = jnp.linspace(-1.0, 1.0, N, dtype=jnp.float32)
    _, vjp = jax.vjp(vec_add, a, b)
    ga, gb = vjp(ct)
    assert jnp.array_equal(ga, ct)
    assert jnp.array_equal(gb, ct)


def test_forward_unchanged():
    a = jnp.arange(N, dtype=jnp.float32)
    b = jnp.ones(N, dtype=jnp.float32) * 2.0
    assert jnp.allclose(jax.jit(vec_add)(a, b), a + b)


def test_grad_without_custom_vjp_raises():
    a = jnp.ones(N, dtype=jnp.float32)
    with pytest.raises(Exception):
        jax.grad(lambda x, y: jnp.sum(_vec_add_impl(x, y)), argnums=0)(a, a)


A = jnp.arange(1, N + 1, dtype=jnp.float32)          # 1..256
B = jnp.linspace(0.5, 2.0, N, dtype=jnp.float32)     # non-unit, non-uniform


def test_mul_grad_is_other_operand():
    ga, gb = jax.grad(lambda x, y: jnp.sum(mul(x, y)), argnums=(0, 1))(A, B)
    assert jnp.array_equal(ga, B)      # d/da sum(a*b) == b
    assert jnp.array_equal(gb, A)


def test_mul_vjp_scales_cotangent():
    ct = jnp.linspace(-1.0, 1.0, N, dtype=jnp.float32)
    _, vjp = jax.vjp(mul, A, B)
    ga, gb = vjp(ct)
    assert jnp.array_equal(ga, ct * B)
    assert jnp.array_equal(gb, ct * A)


def test_mul_forward_unchanged():
    assert jnp.allclose(jax.jit(mul)(A, B), A * B)


# The sign crossing falls at index 127.5, so no element is exactly zero and the
# ambiguous subgradient at the origin never comes up.
R = jnp.linspace(-2.0, 2.0, N, dtype=jnp.float32)
# Signed and non-monotonic, so it is uncorrelated with R: a select with its
# branches swapped cannot coincidentally produce the expected answer.
CT = jnp.cos(jnp.arange(N, dtype=jnp.float32))


def test_relu_forward_matches_jnp():
    assert jnp.array_equal(jax.jit(relu)(R), jnp.maximum(R, 0.0))


def test_relu_vjp_masks_cotangent():
    _, vjp = jax.vjp(relu, R)
    (ga,) = vjp(CT)
    # Pure select, no arithmetic, so this is exact rather than approximate.
    assert jnp.array_equal(ga, jnp.where(R > 0, CT, 0.0))


def test_relu_grad_is_step():
    ga = jax.grad(lambda x: jnp.sum(relu(x)))(R)
    assert jnp.array_equal(ga, (R > 0).astype(jnp.float32))


def test_relu_vjp_exercises_both_branches():
    """Guard against test data that silently stops covering one side."""
    _, vjp = jax.vjp(relu, R)
    (ga,) = vjp(CT)
    assert jnp.any(ga == 0.0)
    assert jnp.any(ga != 0.0)