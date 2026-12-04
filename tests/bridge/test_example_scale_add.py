# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 The jax-flydsl Authors.
"""examples/scale_add.py, the worked example in PORTING.md, behaves as the guide says.

Covers the properties a ported op should have: any input rank, a gradient that reaches
both operands, and use under jit and lax.scan (the way a model layer stack calls it).
"""

import pytest

pytest.importorskip("flydsl", reason="requires the FlyDSL compiler wheel")

import jax
import jax.numpy as jnp
import numpy as np

from examples.scale_add import PER_BLOCK, scale_add

ALPHA = 0.5
SHAPE = (8, PER_BLOCK // 8 * 2)  # 2 * PER_BLOCK elements, rank 2


def _f32(x):
    return x.astype(jnp.float32)


@pytest.fixture
def ab():
    k1, k2 = jax.random.split(jax.random.key(0))
    return jax.random.normal(k1, SHAPE, jnp.bfloat16), jax.random.normal(k2, SHAPE, jnp.bfloat16)


def test_matches_reference(ab):
    a, b = ab
    got = scale_add(a, b, ALPHA)
    assert got.shape == SHAPE and got.dtype == jnp.bfloat16
    # One bf16 rounding of the f32 result.
    np.testing.assert_allclose(_f32(got), _f32(a) + ALPHA * _f32(b), rtol=1e-2, atol=1e-2)


def test_gradients_reach_both_operands(ab):
    a, b = ab
    ct = jax.random.normal(jax.random.key(2), SHAPE, jnp.bfloat16)  # non-uniform, so a dropped cotangent fails
    da, db = jax.vjp(lambda x, y: scale_add(x, y, ALPHA), a, b)[1](ct)
    assert jnp.array_equal(da, ct)
    np.testing.assert_allclose(_f32(db), ALPHA * _f32(ct), rtol=1e-2, atol=1e-2)


def test_under_jit_and_scan(ab):
    """A layer stack: each step adds a scaled slice. Same result as the plain loop."""
    a, b = ab
    stack = jnp.stack([b, 2 * b, 3 * b])

    def run(h, xs):
        return jax.lax.scan(lambda h, x: (scale_add(h, x, ALPHA), None), h, xs)[0]

    want = a
    for x in stack:
        want = scale_add(want, x, ALPHA)
    assert jnp.array_equal(jax.jit(run)(a, stack), want)


def test_rejects_ragged_size_and_dtype(ab):
    a, b = ab
    with pytest.raises(ValueError, match="multiple of"):
        scale_add(a[:3], b[:3], ALPHA)
    with pytest.raises(ValueError, match="bfloat16"):
        scale_add(_f32(a), _f32(b), ALPHA)
