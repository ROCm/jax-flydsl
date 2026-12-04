# Copyright 2025 The jax-flydsl Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""Elementwise relu kernel for jax-flydsl, with a hand-written backward.

Companion to ``vec_add`` and ``mul``. Unlike those, the backward here is a
separate kernel rather than a reuse of the forward: ``max`` is not its own
derivative, so the VJP needs a compare-and-select over the saved input.

Example:
    c = jax.jit(relu)(a)
"""

import jax
import jax.numpy as jnp

import flydsl.compiler as flyc
import flydsl.expr as fx
from jax_flydsl.kernels import buffer_ops
from flydsl.expr.typing import T
from flydsl._mlir.dialects.arith import CmpFPredicate

from jax_flydsl import flydsl_call

BLOCK = 256


def build_relu_module(N: int, block: int = BLOCK):
    """Build a FlyDSL launcher for elementwise relu of a length-N vector."""

    @flyc.kernel
    def relu_kernel(A: fx.Tensor, C: fx.Tensor):
        tid = fx.thread_idx.x + fx.block_idx.x * fx.Int32(block)
        rsrc_a = buffer_ops.create_buffer_resource(A, max_size=True)
        rsrc_c = buffer_ops.create_buffer_resource(C, max_size=True)
        a = buffer_ops.buffer_load(rsrc_a, tid, vec_width=1, dtype=T.f32)
        # maximumf rather than cmpf+select: the cmpf wrapper is fussier about
        # its predicate argument, and max(x, 0) needs no predicate at all.
        c = fx.Float32(a).maximumf(fx.Float32(0.0))
        buffer_ops.buffer_store(c, rsrc_c, tid)

    @flyc.jit
    def relu_launcher(A: fx.Tensor, C: fx.Tensor):
        relu_kernel(A, C).launch(
            grid=(N // block, 1, 1),
            block=(block, 1, 1),
        )

    return relu_launcher


def build_relu_bwd_module(N: int, block: int = BLOCK):
    """Build a FlyDSL launcher for the relu backward: abar = cbar where a > 0."""

    @flyc.kernel
    def relu_bwd_kernel(A: fx.Tensor, CB: fx.Tensor, AB: fx.Tensor):
        tid = fx.thread_idx.x + fx.block_idx.x * fx.Int32(block)
        rsrc_a = buffer_ops.create_buffer_resource(A, max_size=True)
        rsrc_cb = buffer_ops.create_buffer_resource(CB, max_size=True)
        rsrc_ab = buffer_ops.create_buffer_resource(AB, max_size=True)
        a = buffer_ops.buffer_load(rsrc_a, tid, vec_width=1, dtype=T.f32)
        cb = buffer_ops.buffer_load(rsrc_cb, tid, vec_width=1, dtype=T.f32)
        zero = fx.Float32(0.0)
        pred = fx.arith.cmpf(CmpFPredicate.OGT, fx.Float32(a), zero)
        ab = fx.arith.select(pred, fx.Float32(cb), zero)
        buffer_ops.buffer_store(ab, rsrc_ab, tid)

    @flyc.jit
    def relu_bwd_launcher(A: fx.Tensor, CB: fx.Tensor, AB: fx.Tensor):
        relu_bwd_kernel(A, CB, AB).launch(
            grid=(N // block, 1, 1),
            block=(block, 1, 1),
        )

    return relu_bwd_launcher


def _check(name: str, a: jax.Array) -> int:
    if a.dtype != jnp.float32:
        raise ValueError(f"{name}: only float32 supported, got {a.dtype}")
    N = a.shape[0]
    if N % BLOCK != 0:
        raise ValueError(f"{name}: N={N} must be a multiple of BLOCK={BLOCK}")
    return N


def _relu_impl(a: jax.Array) -> jax.Array:
    """Elementwise relu of a 1D float32 jax array via a FlyDSL kernel."""
    N = _check("relu", a)
    return flydsl_call(
        a,
        kernel=build_relu_module(N=N, block=BLOCK),
        out_shape=jax.ShapeDtypeStruct((N,), jnp.float32),
    )


def _relu_bwd_impl(a: jax.Array, cbar: jax.Array) -> jax.Array:
    """Relu backward via a FlyDSL kernel: cbar where a > 0, else 0."""
    if a.shape != cbar.shape:
        raise ValueError(f"relu_bwd: shape mismatch {a.shape} vs {cbar.shape}")
    N = _check("relu_bwd", a)
    return flydsl_call(
        a,
        cbar,
        kernel=build_relu_bwd_module(N=N, block=BLOCK),
        out_shape=jax.ShapeDtypeStruct((N,), jnp.float32),
    )


@jax.custom_vjp
def relu(a: jax.Array) -> jax.Array:
    """Elementwise relu of a 1D float32 jax array via a FlyDSL kernel.

    Differentiable: the VJP masks the incoming cotangent by the sign of the
    input, so the input is saved as a residual.
    """
    return _relu_impl(a)


def _relu_fwd(a):
    return _relu_impl(a), a


def _relu_bwd(res, cbar):
    a = res
    return (_relu_bwd_impl(a, cbar),)


relu.defvjp(_relu_fwd, _relu_bwd)
