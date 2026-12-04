# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 The jax-flydsl Authors.
"""Dense bf16 GEMM in its three layouts, and the gradient built from them."""

import pytest

pytest.importorskip("flydsl", reason="requires the FlyDSL compiler wheel")

# Integration test: builds a FlyDSL kernel (imports flydsl at build time).
pytestmark = pytest.mark.integration

import jax
import jax.numpy as jnp
import numpy as np
from tests._numerics import max_rel_err

from jax_flydsl.ops.gemm_bf16 import (
    gemm_bf16,
    gemm_bf16_nn,
    gemm_bf16_nt,
    gemm_bf16_tn,
)

# Deliberately unequal, so a wrong layout cannot pass by symmetry. Each must be
# a multiple of 64 and >= 128: the forward contracts over K, dgrad over N, and
# wgrad over M.
M, N, K = 384, 512, 256

# bf16 keeps ~8 mantissa bits, so a K-long accumulation lands near 1e-3 relative.
TOL = 8e-3


def _bf16(rng, *shape):
    return jnp.asarray(rng.standard_normal(shape) / 8, dtype=jnp.bfloat16)


def _f32(x):
    return jnp.asarray(x, jnp.float32)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_nt_matches_matmul(rng):
    """C = A @ B.T, the forward layout."""
    a, b = _bf16(rng, M, K), _bf16(rng, N, K)
    got = gemm_bf16_nt(a, b)
    assert got.shape == (M, N)
    assert got.dtype == jnp.bfloat16
    assert max_rel_err(got, _f32(a) @ _f32(b).T) < TOL


def test_nn_matches_matmul(rng):
    """C = A @ B, the dgrad layout."""
    a, b = _bf16(rng, M, K), _bf16(rng, K, N)
    got = gemm_bf16_nn(a, b)
    assert got.shape == (M, N)
    assert max_rel_err(got, _f32(a) @ _f32(b)) < TOL


def test_tn_matches_matmul(rng):
    """C = A.T @ B, the wgrad layout."""
    a, b = _bf16(rng, K, M), _bf16(rng, K, N)
    got = gemm_bf16_tn(a, b)
    assert got.shape == (M, N)
    assert max_rel_err(got, _f32(a).T @ _f32(b)) < TOL


def test_vjp_matches_jax_reference(rng):
    """Both gradients, against JAX differentiating the same op in f32."""
    a, b = _bf16(rng, M, K), _bf16(rng, N, K)
    ct = _bf16(rng, M, N)  # non-uniform, so a dropped cotangent cannot pass

    _, ref_vjp = jax.vjp(lambda x, y: x @ y.T, _f32(a), _f32(b))
    ref_da, ref_db = ref_vjp(_f32(ct))

    _, vjp = jax.vjp(gemm_bf16, a, b)
    da, db = vjp(ct)

    assert da.shape == (M, K)
    assert db.shape == (N, K)
    assert max_rel_err(da, ref_da) < TOL
    assert max_rel_err(db, ref_db) < TOL


@pytest.mark.parametrize("m, n, k", [(384, 320, 256), (384, 512, 320), (256, 448, 384)])
def test_widths_off_the_256_tile(rng, m, n, k):
    """N (and, through the backward, K) not a multiple of the 256-wide tile.

    NN and TN store without a column mask unless told the tail, and an unmasked
    tail writes into the next row. The backward runs NN and TN with output width K,
    so an off-tile K is the case that reaches it from gemm_bf16.
    """
    a, b_kn = _bf16(rng, m, k), _bf16(rng, k, n)
    assert max_rel_err(gemm_bf16_nn(a, b_kn), _f32(a) @ _f32(b_kn)) < TOL
    assert max_rel_err(gemm_bf16_tn(jnp.asarray(a.T), b_kn), _f32(a) @ _f32(b_kn)) < TOL

    b = jnp.asarray(b_kn.T)
    ct = _bf16(rng, m, n)
    _, ref_vjp = jax.vjp(lambda x, y: x @ y.T, _f32(a), _f32(b))
    ref_da, ref_db = ref_vjp(_f32(ct))
    da, db = jax.vjp(gemm_bf16, a, b)[1](ct)
    assert max_rel_err(da, ref_da) < TOL
    assert max_rel_err(db, ref_db) < TOL


def test_vjp_under_jit(rng):
    """jit must not change the result; the kernels run inside a traced graph."""
    a, b = _bf16(rng, M, K), _bf16(rng, N, K)
    ct = _bf16(rng, M, N)

    def grads(x, y, c):
        return jax.vjp(gemm_bf16, x, y)[1](c)

    eager_da, eager_db = grads(a, b, ct)
    jit_da, jit_db = jax.jit(grads)(a, b, ct)

    assert jnp.array_equal(eager_da, jit_da)
    assert jnp.array_equal(eager_db, jit_db)


def test_dgrad_uses_cotangent(rng):
    """A zero cotangent must zero both gradients, a scaled one must scale them."""
    a, b = _bf16(rng, M, K), _bf16(rng, N, K)
    _, vjp = jax.vjp(gemm_bf16, a, b)

    zero_da, zero_db = vjp(jnp.zeros((M, N), jnp.bfloat16))
    assert jnp.all(zero_da == 0)
    assert jnp.all(zero_db == 0)

    ct = _bf16(rng, M, N)
    da1, db1 = vjp(ct)
    da2, db2 = vjp(jnp.asarray(_f32(ct) * 2, jnp.bfloat16))
    assert max_rel_err(da2, _f32(da1) * 2) < TOL
    assert max_rel_err(db2, _f32(db1) * 2) < TOL


def test_forward_only_ignores_m_n_constraints(rng):
    """gemm_bf16_nt contracts over K alone, so M and N need not be tile-aligned."""
    a, b = _bf16(rng, 100, K), _bf16(rng, 130, K)
    got = gemm_bf16_nt(a, b)
    assert got.shape == (100, 130)
    assert max_rel_err(got, _f32(a) @ _f32(b).T) < TOL


@pytest.mark.parametrize(
    "bad_k, reason",
    [(96, "not a multiple of 64"), (64, "below the two-iteration minimum")],
)
def test_rejects_unsupported_k(rng, bad_k, reason):
    a, b = _bf16(rng, M, bad_k), _bf16(rng, N, bad_k)
    with pytest.raises(ValueError, match="K="):
        gemm_bf16_nt(a, b)


def test_rejects_non_bf16(rng):
    a = jnp.zeros((M, K), jnp.float32)
    b = jnp.zeros((N, K), jnp.float32)
    with pytest.raises(ValueError, match="bfloat16"):
        gemm_bf16_nt(a, b)
