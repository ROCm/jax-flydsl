# SPDX-License-Identifier: Apache-2.0
"""``y = a + alpha * b`` over bf16 arrays: the smallest kernel with the shape of a real one.

Where ``vec_add`` shows the bridge, this shows what a production port adds: bf16 data
loaded eight elements per thread, a runtime scalar, any input rank, and a gradient.
It is the worked example in PORTING.md; read that for the reasoning.

    kernel  (FlyDSL, no JAX)   build_scale_add_module
    op      (JAX)              scale_add: checks, flydsl_call, custom_vjp
"""

import functools
from functools import partial

import flydsl.compiler as flyc
import flydsl.expr as fx
import jax
import jax.numpy as jnp
from flydsl._mlir.dialects import vector

from jax_flydsl import flydsl_call
from jax_flydsl.kernels.buffer_ops import buffer_load, buffer_store, create_buffer_resource

VEC = 8  # bf16 elements each thread loads and stores at once
BLOCK = 256  # threads per block
PER_BLOCK = VEC * BLOCK


@functools.lru_cache(maxsize=None)  # one launcher per length, not one per call
def build_scale_add_module(n: int):
    """Launcher for ``y = a + alpha * b`` over flat bf16 buffers of ``n`` elements."""
    assert n % PER_BLOCK == 0

    @flyc.kernel
    def kernel(A: fx.Tensor, B: fx.Tensor, Y: fx.Tensor, alpha: fx.Float32):
        f32v = fx.T.vec(VEC, fx.T.f32)
        bf16v = fx.T.vec(VEC, fx.T.bf16)
        off = (fx.block_idx.x * fx.Int32(BLOCK) + fx.thread_idx.x) * fx.Int32(VEC)
        ra, rb, ry = (create_buffer_resource(t, max_size=True) for t in (A, B, Y))
        a = fx.arith.extf(f32v, buffer_load(ra, off, vec_width=VEC, dtype=fx.T.bf16))
        b = fx.arith.extf(f32v, buffer_load(rb, off, vec_width=VEC, dtype=fx.T.bf16))
        y = fx.arith.addf(a, fx.arith.mulf(b, vector.broadcast(f32v, fx.as_ir_value(alpha))))
        buffer_store(fx.arith.trunc_f(bf16v, y), ry, off)

    @flyc.jit
    def launcher(A: fx.Tensor, B: fx.Tensor, Y: fx.Tensor, alpha: fx.Float32):
        kernel(A, B, Y, alpha).launch(grid=(n // PER_BLOCK, 1, 1), block=(BLOCK, 1, 1))

    return launcher


def _scale_add(a: jax.Array, b: jax.Array, alpha: float) -> jax.Array:
    if a.shape != b.shape:
        raise ValueError(f"scale_add: shape mismatch {a.shape} vs {b.shape}")
    if a.dtype != jnp.bfloat16 or b.dtype != jnp.bfloat16:
        raise ValueError(f"scale_add: only bfloat16 supported, got {a.dtype} and {b.dtype}")
    # The kernel runs without bounds checks, so a ragged tail would read and write past the end.
    if a.size % PER_BLOCK:
        raise ValueError(f"scale_add: size {a.size} must be a multiple of {PER_BLOCK}")
    y = flydsl_call(
        a.reshape(-1),  # the kernel indexes flat memory, so any rank works
        b.reshape(-1),
        kernel=build_scale_add_module(a.size),
        out_shape=jax.ShapeDtypeStruct((a.size,), jnp.bfloat16),
        scalars={"alpha": alpha},  # a Python number known at trace time
    )
    return y.reshape(a.shape)


# alpha is nondiff so custom_vjp leaves it a Python number; the bridge needs it concrete.
@partial(jax.custom_vjp, nondiff_argnums=(2,))
def scale_add(a: jax.Array, b: jax.Array, alpha: float) -> jax.Array:
    """``a + alpha * b``. Differentiable in ``a`` and ``b``; ``alpha`` is a constant."""
    return _scale_add(a, b, alpha)


def _fwd(a, b, alpha):
    return _scale_add(a, b, alpha), None  # nothing to save: the gradients need only g and alpha


def _bwd(alpha, _, g):
    # d/da is the cotangent itself; d/db is alpha * g, the forward kernel again with a = 0.
    return g, _scale_add(jnp.zeros_like(g), g, alpha)


scale_add.defvjp(_fwd, _bwd)
