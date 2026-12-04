# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 The jax-flydsl Authors.
"""examples/operator_usage.py runs, and matches float32 math.

The functions are the usage examples in jax_flydsl/ops/README.md, so this keeps them honest.
Bounds are one bf16 rounding for the GEMM and SwiGLU, and the few percent an E4M3 element with one
power-of-two scale per 32 loses for the quantizers.
"""

import pytest

pytest.importorskip("flydsl", reason="requires the FlyDSL compiler wheel")

# Integration test: builds FlyDSL kernels (imports flydsl at build time).
pytestmark = pytest.mark.integration

import jax
import jax.numpy as jnp
import numpy as np
from tests._numerics import frob_rel_err

from examples.operator_usage import dense_layouts, mlp, quantize_roundtrip

M, D, I = 256, 256, 256  # M is a multiple of 256, the SwiGLU row block


def _f32(x):
    return x.astype(jnp.float32)


def _bf16(key, *shape, scale=1.0):
    return (jax.random.normal(key, shape, jnp.float32) * scale).astype(jnp.bfloat16)


def _mlp_ref(x, w_gate_up, w_down, probs=None):
    h = _f32(x) @ _f32(w_gate_up).T
    gate, up = jnp.split(jnp.clip(h, -10.0, 10.0), 2, axis=-1)  # swiglu clamps both halves
    act = jax.nn.silu(gate) * up
    if probs is not None:
        act = act * probs[:, None]
    return act @ _f32(w_down).T


@pytest.fixture
def mlp_inputs():
    k = jax.random.split(jax.random.key(0), 4)
    x = _bf16(k[0], M, D, scale=0.5)
    w_gate_up = _bf16(k[1], 2 * I, D, scale=0.1)
    w_down = _bf16(k[2], D, I, scale=0.1)
    probs = jax.random.uniform(k[3], (M,), jnp.float32, 0.1, 1.0)
    return x, w_gate_up, w_down, probs


@pytest.mark.parametrize("with_probs", [False, True], ids=["no_probs", "probs"])
def test_mlp_forward_and_gradients(mlp_inputs, with_probs):
    x, w_gate_up, w_down, probs = mlp_inputs
    p = probs if with_probs else None
    got = mlp(x, w_gate_up, w_down, p)
    assert got.shape == (M, D) and got.dtype == jnp.bfloat16
    assert frob_rel_err(got, _mlp_ref(x, w_gate_up, w_down, p)) < 2e-2

    args = (x, w_gate_up, w_down) + ((probs,) if with_probs else ())
    argnums = tuple(range(len(args)))
    loss = lambda f: lambda *a: (_f32(f(*a)) ** 2).sum()
    got_g = jax.grad(loss(mlp), argnums)(*args)
    ref_g = jax.grad(loss(_mlp_ref), argnums)(*(_f32(a) for a in args))
    for name, a, b in zip(("dx", "dw_gate_up", "dw_down", "dprobs"), got_g, ref_g):
        assert frob_rel_err(a, b) < 5e-2, name


def test_dense_layouts_agree_with_matmul():
    k = jax.random.split(jax.random.key(1), 3)
    a, w, b = _bf16(k[0], 256, 256), _bf16(k[1], 384, 256), _bf16(k[2], 256, 384)
    a_t = jnp.asarray(a.T)
    c_nt, c_nn, c_tn = dense_layouts(a, w, b, a_t)
    assert c_nt.shape == (256, 384) and c_nn.shape == (256, 384) and c_tn.shape == (256, 384)
    assert frob_rel_err(c_nt, _f32(a) @ _f32(w).T) < 1e-2
    assert frob_rel_err(c_nn, _f32(a) @ _f32(b)) < 1e-2
    assert frob_rel_err(c_tn, _f32(a_t).T @ _f32(b)) < 1e-2


def test_quantize_roundtrip_recovers_the_inputs():
    g, k_dim, n = 4, 256, 256
    sizes = np.array([100, 60, 200, 40])
    offsets = jnp.asarray(np.concatenate([[0], np.cumsum(sizes)]), jnp.int32)
    ks = jax.random.split(jax.random.key(2), 2)
    x = _bf16(ks[0], int(sizes.sum()), n)
    w = _bf16(ks[1], g, k_dim, n)
    experts, w_col, w_row = quantize_roundtrip(x, offsets, w)
    for e, (rows, size) in enumerate(zip(experts, sizes)):
        assert rows.shape == (size, n)
        assert frob_rel_err(rows, _f32(x[offsets[e] : offsets[e + 1]])) < 0.08, f"expert {e}"
    assert frob_rel_err(w_col, _f32(w)) < 0.08
    assert frob_rel_err(w_row, _f32(jnp.swapaxes(w, 1, 2))) < 0.08
