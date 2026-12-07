# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The jax-flydsl Authors.
"""Repeat-launch stability of the fixed-K bf16 pipeline, dense and grouped, NT and NN.

The pipeline's two wave groups run one barrier apart, and an LDS refill by one group can race reads the
other still has in flight (the b0 window drained in gemm_bf16.py, Primus-Turbo #724). Such a race is
latency-dependent and rarely fires, so this test cannot prove it absent; it is a guard that every launch
of the same inputs is bitwise identical and matches a float32 reference. K = 2048 runs the main loop
(K / 64 - 2 = 30 steps); at K = 128 or 256 it barely runs.
"""

import pytest

pytest.importorskip("flydsl", reason="requires the FlyDSL compiler wheel")

# Integration test: builds a FlyDSL kernel (imports flydsl at build time).
pytestmark = pytest.mark.integration

import jax
import jax.numpy as jnp
import numpy as np
from tests._numerics import max_rel_err, offsets_from_sizes

from jax_flydsl.ops.gemm_bf16 import gemm_bf16_nn, gemm_bf16_nt
from jax_flydsl.ops.grouped_gemm_bf16 import grouped_gemm_bf16_nn, grouped_gemm_bf16_nt

M, N, K = 2048, 1024, 2048
SIZES = [700, 0, 1100, 248]  # uneven, one empty expert, a short tile per expert
CALLS = 20
TOL = 8e-3


def _bf16(rng, *shape):
    return jnp.asarray(rng.standard_normal(shape) / 8, dtype=jnp.bfloat16)


def _grouped_ref(a, b, sizes, nt):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    out, r = np.zeros((a.shape[0], b.shape[1] if nt else b.shape[2]), np.float32), 0
    for g, s in enumerate(sizes):
        out[r : r + s] = a[r : r + s] @ (b[g].T if nt else b[g])
        r += s
    return out


def _case(name, rng):
    if name == "dense_nt":
        a, b = _bf16(rng, M, K), _bf16(rng, N, K)
        return jax.jit(gemm_bf16_nt), (a, b), np.asarray(a, np.float32) @ np.asarray(b, np.float32).T
    if name == "dense_nn":
        a, b = _bf16(rng, M, K), _bf16(rng, K, N)
        return jax.jit(gemm_bf16_nn), (a, b), np.asarray(a, np.float32) @ np.asarray(b, np.float32)
    offs = offsets_from_sizes(SIZES)
    g = len(SIZES)
    if name == "grouped_nt":
        a, b = _bf16(rng, M, K), _bf16(rng, g, N, K)
        return jax.jit(grouped_gemm_bf16_nt), (a, b, offs), _grouped_ref(a, b, SIZES, nt=True)
    a, b = _bf16(rng, M, K), _bf16(rng, g, K, N)
    return jax.jit(grouped_gemm_bf16_nn), (a, b, offs), _grouped_ref(a, b, SIZES, nt=False)


@pytest.mark.parametrize("name", ["dense_nt", "dense_nn", "grouped_nt", "grouped_nn"])
def test_repeat_bitwise(name):
    fn, args, ref = _case(name, np.random.default_rng(7))
    first = np.asarray(fn(*args))
    assert max_rel_err(first, ref) < TOL
    outs = [fn(*args) for _ in range(CALLS)]
    for i, out in enumerate(outs):
        np.testing.assert_array_equal(np.asarray(out).view(np.uint16), first.view(np.uint16), err_msg=f"call {i + 1}")
