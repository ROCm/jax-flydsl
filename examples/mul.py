# Copyright 2025 The jax-flydsl Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""Elementwise multiply kernel for jax-flydsl.

Companion to ``vec_add``. Same pattern, different op.

Example:
    c = jax.jit(mul)(a, b)
"""

import jax
import jax.numpy as jnp

import flydsl.compiler as flyc
import flydsl.expr as fx
from jax_flydsl.kernels import buffer_ops
from flydsl.expr.typing import T

from jax_flydsl import flydsl_call

BLOCK = 256


def build_mul_module(N: int, block: int = BLOCK):
    """Build a FlyDSL launcher for elementwise multiply of two length-N vectors."""

    @flyc.kernel
    def mul_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        tid = fx.thread_idx.x + fx.block_idx.x * fx.Int32(block)
        rsrc_a = buffer_ops.create_buffer_resource(A, max_size=True)
        rsrc_b = buffer_ops.create_buffer_resource(B, max_size=True)
        rsrc_c = buffer_ops.create_buffer_resource(C, max_size=True)
        a = buffer_ops.buffer_load(rsrc_a, tid, vec_width=1, dtype=T.f32)
        b = buffer_ops.buffer_load(rsrc_b, tid, vec_width=1, dtype=T.f32)
        c = a * b
        buffer_ops.buffer_store(c, rsrc_c, tid)

    @flyc.jit
    def mul_launcher(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        mul_kernel(A, B, C).launch(
            grid=(N // block, 1, 1),
            block=(block, 1, 1),
        )

    return mul_launcher


def _mul_impl(a: jax.Array, b: jax.Array) -> jax.Array:
    """Elementwise multiply of two 1D float32 jax arrays via a FlyDSL kernel."""
    if a.shape != b.shape:
        raise ValueError(f"mul: shape mismatch {a.shape} vs {b.shape}")
    if a.dtype != jnp.float32:
        raise ValueError(f"mul: only float32 supported, got {a.dtype}")
    N = a.shape[0]
    if N % BLOCK != 0:
        raise ValueError(f"mul: N={N} must be a multiple of BLOCK={BLOCK}")
    return flydsl_call(
        a,
        b,
        kernel=build_mul_module(N=N, block=BLOCK),
        out_shape=jax.ShapeDtypeStruct((N,), jnp.float32),
    )

@jax.custom_vjp
def mul(a: jax.Array, b: jax.Array) -> jax.Array:
    """Elementwise multiply of two 1D float32 jax arrays via a FlyDSL kernel.

    Differentiable: the VJP scales the incoming cotangent by the *other*
    operand, so both operands are saved as residuals.
    """
    return _mul_impl(a, b)


def _mul_fwd(a, b):
    return _mul_impl(a, b), (a, b)


def _mul_bwd(res, cbar):
    a, b = res
    return _mul_impl(cbar, b), _mul_impl(cbar, a)


mul.defvjp(_mul_fwd, _mul_bwd)