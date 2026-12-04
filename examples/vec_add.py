# Copyright 2025 The jax-flydsl Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""Elementwise vector add kernel for jax-flydsl.

A minimal FlyDSL kernel + JAX wrapper. Useful as a smoke test for the
jax-flydsl bridge and as a reference for authoring new kernels.

Example:
    c = jax.jit(vec_add)(a, b)
"""

import jax
import jax.numpy as jnp

import flydsl.compiler as flyc
import flydsl.expr as fx
from jax_flydsl.kernels import buffer_ops
from flydsl.expr.typing import T

from jax_flydsl import flydsl_call

BLOCK = 256


def build_vec_add_module(N: int, block: int = BLOCK):
    """Build a FlyDSL launcher for elementwise add of two length-N vectors."""

    @flyc.kernel
    def vec_add_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        tid = fx.thread_idx.x + fx.block_idx.x * fx.Int32(block)
        rsrc_a = buffer_ops.create_buffer_resource(A, max_size=True)
        rsrc_b = buffer_ops.create_buffer_resource(B, max_size=True)
        rsrc_c = buffer_ops.create_buffer_resource(C, max_size=True)
        a = buffer_ops.buffer_load(rsrc_a, tid, vec_width=1, dtype=T.f32)
        b = buffer_ops.buffer_load(rsrc_b, tid, vec_width=1, dtype=T.f32)
        c = a + b
        buffer_ops.buffer_store(c, rsrc_c, tid)

    @flyc.jit
    def vec_add_launcher(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        vec_add_kernel(A, B, C).launch(
            grid=(N // block, 1, 1),
            block=(block, 1, 1),
        )

    return vec_add_launcher


def _vec_add_impl(a: jax.Array, b: jax.Array) -> jax.Array:
    """Elementwise add of two 1D float32 jax arrays via a FlyDSL kernel."""
    if a.shape != b.shape:
        raise ValueError(f"vec_add: shape mismatch {a.shape} vs {b.shape}")
    if a.dtype != jnp.float32:
        raise ValueError(f"vec_add: only float32 supported, got {a.dtype}")
    N = a.shape[0]
    if N % BLOCK != 0:
        raise ValueError(f"vec_add: N={N} must be a multiple of BLOCK={BLOCK}")
    return flydsl_call(
        a,
        b,
        kernel=build_vec_add_module(N=N, block=BLOCK),
        out_shape=jax.ShapeDtypeStruct((N,), jnp.float32),
    )

@jax.custom_vjp
def vec_add(a: jax.Array, b: jax.Array) -> jax.Array:
    """Elementwise add of two 1D float32 jax arrays via a FlyDSL kernel.

    Differentiable: addition passes the cotangent through to both operands
    unchanged, so there is nothing to save as a residual.
    """
    return _vec_add_impl(a, b)


def _vec_add_fwd(a, b):
    return _vec_add_impl(a, b), None


def _vec_add_bwd(_, cbar):
    return cbar, cbar


vec_add.defvjp(_vec_add_fwd, _vec_add_bwd)

