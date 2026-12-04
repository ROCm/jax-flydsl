# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 The jax-flydsl Authors.
"""SwiGLU with a fused routing weight, and the gradients built from it."""

import pytest

pytest.importorskip("flydsl", reason="requires the FlyDSL compiler wheel")

# Integration test: builds a FlyDSL kernel (imports flydsl at build time).
pytestmark = pytest.mark.integration

import jax
import jax.numpy as jnp
import numpy as np
from tests._numerics import max_rel_err

from jax_flydsl.kernels.swiglu import DEFAULT_BLOCK_THREADS
from jax_flydsl.ops.swiglu import (
    ACTIVATION_CLAMP,
    ROW_BLOCK,
    VEC,
    swiglu,
    swiglu_backward,
    swiglu_forward,
)

# Two row blocks, so the kernel's grid-stride row loop runs more than once.
M, I = 2 * ROW_BLOCK, 128

# One full column tile plus a short one, which is the case that needs the
# kernel's lane guards: the tail lanes read out of bounds and have to be masked
# out of both the store and the gate reduction. Derived from the tile width so
# it stays a partial tail if the default block size changes.
I_TAIL = VEC * DEFAULT_BLOCK_THREADS + VEC

TOL = 8e-3


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def _inputs(rng, m=M, i=I):
    x = jnp.asarray(rng.standard_normal((m, 2 * i)), jnp.bfloat16)
    scale = jnp.asarray(rng.standard_normal((m,)), jnp.float32)
    dact = jnp.asarray(rng.standard_normal((m, i)), jnp.bfloat16)
    return x, scale, dact


def _ref(x, scale=None):
    """SwiGLU as the kernel defines it: clamp both halves, silu the gate.

    Computed in f32 from bf16 inputs and rounded once at the end, which is what
    the kernel does, so the two should agree to bf16 rounding and not merely to
    bf16 tolerance.
    """
    i = x.shape[1] // 2
    xf = x.astype(jnp.float32)
    gate = jnp.clip(xf[:, :i], -ACTIVATION_CLAMP, ACTIVATION_CLAMP)
    up = jnp.clip(xf[:, i:], -ACTIVATION_CLAMP, ACTIVATION_CLAMP)
    act = (gate * jax.nn.sigmoid(gate)) * up
    if scale is not None:
        act = act * scale[:, None]
    return act.astype(jnp.bfloat16)


def _grads(fn, x, scale, dact):
    """Gradients of ``sum(fn(x, scale) * dact)`` w.r.t. both inputs."""

    def loss(x, scale):
        return (fn(x, scale).astype(jnp.float32) * dact.astype(jnp.float32)).sum()

    return jax.grad(loss, argnums=(0, 1))(x, scale)


def test_forward_matches_reference(rng):
    x, _, _ = _inputs(rng)
    got = swiglu_forward(x)
    assert got.shape == (M, I)
    assert got.dtype == jnp.bfloat16
    assert max_rel_err(got, _ref(x)) < TOL


def test_forward_applies_scale(rng):
    """The routing weight is folded into the activation, not applied after."""
    x, scale, _ = _inputs(rng)
    got = swiglu_forward(x, scale)
    assert max_rel_err(got, _ref(x, scale)) < TOL
    # And it actually did something: the unscaled result is a different tensor.
    assert max_rel_err(got, _ref(x)) > 0.1


def test_forward_clamps(rng):
    """Inputs outside +/-ACTIVATION_CLAMP saturate; the clamp is part of the op."""
    x = jnp.full((M, 2 * I), 40.0, jnp.bfloat16)
    got = np.asarray(swiglu_forward(x), np.float32)
    # silu(10) * 10, i.e. both halves pinned at the clamp.
    want = (ACTIVATION_CLAMP / (1 + np.exp(-ACTIVATION_CLAMP))) * ACTIVATION_CLAMP
    assert np.abs(got - want).max() / want < TOL


def test_forward_multiple_column_tiles(rng):
    """I past one column tile, with a partial tail tile needing lane guards."""
    x, _, _ = _inputs(rng, i=I_TAIL)
    got = swiglu_forward(x)
    assert got.shape == (M, I_TAIL)
    assert max_rel_err(got, _ref(x)) < TOL


def test_backward_matches_autodiff(rng):
    x, _, dact = _inputs(rng)
    got = swiglu_backward(dact, x)
    assert got.shape == (M, 2 * I)
    assert got.dtype == jnp.bfloat16
    want = jax.grad(
        lambda x: (_ref(x).astype(jnp.float32) * dact.astype(jnp.float32)).sum()
    )(x)
    assert max_rel_err(got, want) < TOL


def test_backward_masks_clamped_elements(rng):
    """Saturated elements get no gradient, so a clamped row's dx is all zero."""
    x = jnp.full((M, 2 * I), 40.0, jnp.bfloat16)
    _, _, dact = _inputs(rng)
    got = np.asarray(swiglu_backward(dact, x), np.float32)
    assert np.abs(got).max() == 0.0


def test_backward_returns_scale_gradient(rng):
    x, scale, dact = _inputs(rng)
    dx, dscale = swiglu_backward(dact, x, scale, return_gate=True)
    assert dx.shape == (M, 2 * I)
    assert dscale.shape == (M,)
    assert dscale.dtype == jnp.float32
    want_dx, want_dscale = _grads(_ref, x, scale, dact)
    assert max_rel_err(dx, want_dx) < TOL
    assert max_rel_err(dscale, want_dscale) < TOL


def test_backward_scale_gradient_with_partial_tail(rng):
    """The gate reduction folds a whole row, so the tail tile must be masked."""
    x, scale, dact = _inputs(rng, i=I_TAIL)
    _, dscale = swiglu_backward(dact, x, scale, return_gate=True)
    _, want = _grads(_ref, x, scale, dact)
    assert max_rel_err(dscale, want) < TOL


def test_backward_recomputes_activation(rng):
    """return_act_w re-emits the forward output instead of keeping it live."""
    x, scale, dact = _inputs(rng)
    _, act_w = swiglu_backward(dact, x, scale, return_act_w=True)
    assert act_w.shape == (M, I)
    assert max_rel_err(act_w, swiglu_forward(x, scale)) < TOL


def test_backward_returns_both_extras(rng):
    """Both extras at once, which is what a fused MoE backward asks for."""
    x, scale, dact = _inputs(rng)
    dx, dscale, act_w = swiglu_backward(
        dact, x, scale, return_gate=True, return_act_w=True
    )
    want_dx, want_dscale = _grads(_ref, x, scale, dact)
    assert max_rel_err(dx, want_dx) < TOL
    assert max_rel_err(dscale, want_dscale) < TOL
    assert max_rel_err(act_w, swiglu_forward(x, scale)) < TOL


def test_custom_vjp_differentiates_both_inputs(rng):
    x, scale, dact = _inputs(rng)
    got = _grads(swiglu, x, scale, dact)
    want = _grads(_ref, x, scale, dact)
    assert max_rel_err(got[0], want[0]) < TOL
    assert max_rel_err(got[1], want[1]) < TOL


def test_custom_vjp_without_scale(rng):
    """scale defaults to None, and the op stays differentiable in x alone."""
    x, _, dact = _inputs(rng)
    assert max_rel_err(swiglu(x), _ref(x)) < TOL
    got = jax.grad(
        lambda x: (swiglu(x).astype(jnp.float32) * dact.astype(jnp.float32)).sum()
    )(x)
    want = jax.grad(
        lambda x: (_ref(x).astype(jnp.float32) * dact.astype(jnp.float32)).sum()
    )(x)
    assert max_rel_err(got, want) < TOL


def test_jit(rng):
    x, scale, _ = _inputs(rng)
    got = jax.jit(swiglu)(x, scale)
    assert max_rel_err(got, _ref(x, scale)) < TOL


@pytest.mark.parametrize(
    "shape, message",
    [
        ((M, 2 * I + 1), "even"),
        ((M, 2 * 12), "multiple of 8"),
        ((ROW_BLOCK + 1, 2 * I), f"multiple of {ROW_BLOCK}"),
    ],
)
def test_rejects_unsupported_shapes(shape, message):
    """The kernel indexes with bounds checking off, so shapes are not negotiable."""
    x = jnp.zeros(shape, jnp.bfloat16)
    with pytest.raises(ValueError, match=message):
        swiglu_forward(x)


def test_rejects_scale_gradient_without_scale(rng):
    x, _, dact = _inputs(rng)
    with pytest.raises(ValueError, match="need scale"):
        swiglu_backward(dact, x, None, return_gate=True)
