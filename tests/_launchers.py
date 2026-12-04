# Copyright 2025 The jax-flydsl Authors. Licensed under the Apache License 2.0.
"""Tiny reusable FlyDSL launchers for the kernel-agnostic bridge tests.

Each launcher exercises one bridge feature (scalars, output positions, aliasing,
multiple outputs, non-f32 dtypes) without depending on any vendored kernel. These
are *launchers* (`@flyc.jit`), not `@flyc.kernel` device functions -- see
CONTEXT.md. Import this module only *after* ``pytest.importorskip("flydsl")``,
since it imports flydsl at module load.
"""

import jax
import jax.numpy as jnp

import flydsl.compiler as flyc
import flydsl.expr as fx
from jax_flydsl.kernels import buffer_ops
from flydsl.expr.typing import T

from jax_flydsl import flydsl_call

_BLOCK = 256


def _unwrap(c):
    """flydsl_call returns a single array for one output, a list for many."""
    return c[0] if isinstance(c, (list, tuple)) else c


# ---------------------------------------------------------------------------
# scale: out = in * alpha   (fx.Float32 runtime scalar)
# ---------------------------------------------------------------------------
def build_scale(N, block=_BLOCK):
    @flyc.kernel
    def k(A: fx.Tensor, C: fx.Tensor, alpha: fx.Float32):
        tid = fx.thread_idx.x + fx.block_idx.x * fx.Int32(block)
        ra = buffer_ops.create_buffer_resource(A, max_size=True)
        rc = buffer_ops.create_buffer_resource(C, max_size=True)
        a = buffer_ops.buffer_load(ra, tid, vec_width=1, dtype=T.f32)
        buffer_ops.buffer_store(a * alpha, rc, tid)

    @flyc.jit
    def launcher(A: fx.Tensor, C: fx.Tensor, alpha: fx.Float32):
        k(A, C, alpha).launch(grid=(N // block, 1, 1), block=(block, 1, 1))

    return launcher


def scale(a, alpha):
    N = a.shape[0]
    return _unwrap(
        flydsl_call(
            a,
            kernel=build_scale(N),
            out_shape=jax.ShapeDtypeStruct((N,), jnp.float32),
            scalars={"alpha": alpha},
        )
    )


# ---------------------------------------------------------------------------
# add_len: out = a + b, grid sized from an fx.Int32 scalar `n`
# (exercises the int-scalar path passing through the bridge uncorrupted)
# ---------------------------------------------------------------------------
def build_add_len(block=_BLOCK):
    @flyc.kernel
    def k(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        tid = fx.thread_idx.x + fx.block_idx.x * fx.Int32(block)
        ra = buffer_ops.create_buffer_resource(A, max_size=True)
        rb = buffer_ops.create_buffer_resource(B, max_size=True)
        rc = buffer_ops.create_buffer_resource(C, max_size=True)
        a = buffer_ops.buffer_load(ra, tid, vec_width=1, dtype=T.f32)
        b = buffer_ops.buffer_load(rb, tid, vec_width=1, dtype=T.f32)
        buffer_ops.buffer_store(a + b, rc, tid)

    @flyc.jit
    def launcher(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, n: fx.Int32):
        grid_x = (n + block - 1) // block
        k(A, B, C).launch(grid=(grid_x, 1, 1), block=(block, 1, 1))

    return launcher


def add_len(a, b):
    N = a.shape[0]
    return _unwrap(
        flydsl_call(
            a,
            b,
            kernel=build_add_len(),
            out_shape=jax.ShapeDtypeStruct((N,), jnp.float32),
            scalars={"n": N},
        )
    )


# ---------------------------------------------------------------------------
# inc (in-place): out = in + 1, single buffer aliased onto itself.
# The aliased arg is counted ONCE (n_inputs + n_outputs - n_aliased == n_buffers),
# so the launcher has a single buffer param that is both read and written.
# ---------------------------------------------------------------------------
def build_inc_inplace(N, block=_BLOCK):
    @flyc.kernel
    def k(C: fx.Tensor):
        tid = fx.thread_idx.x + fx.block_idx.x * fx.Int32(block)
        rc = buffer_ops.create_buffer_resource(C, max_size=True)
        c = buffer_ops.buffer_load(rc, tid, vec_width=1, dtype=T.f32)
        buffer_ops.buffer_store(c + fx.Float32(1.0), rc, tid)

    @flyc.jit
    def launcher(C: fx.Tensor):
        k(C).launch(grid=(N // block, 1, 1), block=(block, 1, 1))

    return launcher


def inc_inplace(a):
    """out = a + 1 with the single output aliased onto the single input."""
    N = a.shape[0]
    return _unwrap(
        flydsl_call(
            a,
            kernel=build_inc_inplace(N),
            out_shape=jax.ShapeDtypeStruct((N,), jnp.float32),
            input_output_aliases={0: 0},
        )
    )


def build_add_inplace(N, block=_BLOCK):
    @flyc.kernel
    def k(C: fx.Tensor, B: fx.Tensor):
        tid = fx.thread_idx.x + fx.block_idx.x * fx.Int32(block)
        rc = buffer_ops.create_buffer_resource(C, max_size=True)
        rb = buffer_ops.create_buffer_resource(B, max_size=True)
        c = buffer_ops.buffer_load(rc, tid, vec_width=1, dtype=T.f32)
        b = buffer_ops.buffer_load(rb, tid, vec_width=1, dtype=T.f32)
        buffer_ops.buffer_store(c + b, rc, tid)

    @flyc.jit
    def launcher(C: fx.Tensor, B: fx.Tensor):
        k(C, B).launch(grid=(N // block, 1, 1), block=(block, 1, 1))

    return launcher


def add_inplace(a, b):
    """out = a + b with the output (first buffer) aliased onto input 0, so b is the only input slot."""
    N = a.shape[0]
    return _unwrap(
        flydsl_call(
            a,
            b,
            kernel=build_add_inplace(N),
            out_shape=jax.ShapeDtypeStruct((N,), jnp.float32),
            output_positions=[0],
            input_output_aliases={0: 0},
        )
    )


# ---------------------------------------------------------------------------
# two_out: c = a + 1, d = a * 2   (multiple outputs, default output_positions)
# ---------------------------------------------------------------------------
def build_two_out(N, block=_BLOCK):
    @flyc.kernel
    def k(A: fx.Tensor, C: fx.Tensor, D: fx.Tensor):
        tid = fx.thread_idx.x + fx.block_idx.x * fx.Int32(block)
        ra = buffer_ops.create_buffer_resource(A, max_size=True)
        rc = buffer_ops.create_buffer_resource(C, max_size=True)
        rd = buffer_ops.create_buffer_resource(D, max_size=True)
        a = buffer_ops.buffer_load(ra, tid, vec_width=1, dtype=T.f32)
        buffer_ops.buffer_store(a + fx.Float32(1.0), rc, tid)
        buffer_ops.buffer_store(a * fx.Float32(2.0), rd, tid)

    @flyc.jit
    def launcher(A: fx.Tensor, C: fx.Tensor, D: fx.Tensor):
        k(A, C, D).launch(grid=(N // block, 1, 1), block=(block, 1, 1))

    return launcher


def two_out(a):
    """Returns [a+1, a*2] as a list (out_shape is a list -> no unwrap)."""
    N = a.shape[0]
    sd = jax.ShapeDtypeStruct((N,), jnp.float32)
    return flydsl_call(a, kernel=build_two_out(N), out_shape=[sd, sd])


# ---------------------------------------------------------------------------
# out_first: launcher(C, A) with the output buffer FIRST (output_positions=[0])
# ---------------------------------------------------------------------------
def build_out_first(N, block=_BLOCK):
    @flyc.kernel
    def k(C: fx.Tensor, A: fx.Tensor):
        tid = fx.thread_idx.x + fx.block_idx.x * fx.Int32(block)
        rc = buffer_ops.create_buffer_resource(C, max_size=True)
        ra = buffer_ops.create_buffer_resource(A, max_size=True)
        a = buffer_ops.buffer_load(ra, tid, vec_width=1, dtype=T.f32)
        buffer_ops.buffer_store(a + fx.Float32(1.0), rc, tid)

    @flyc.jit
    def launcher(C: fx.Tensor, A: fx.Tensor):
        k(C, A).launch(grid=(N // block, 1, 1), block=(block, 1, 1))

    return launcher


def out_first(a):
    N = a.shape[0]
    return _unwrap(
        flydsl_call(
            a,
            kernel=build_out_first(N),
            out_shape=jax.ShapeDtypeStruct((N,), jnp.float32),
            output_positions=[0],
        )
    )


# ---------------------------------------------------------------------------
# out_middle: launcher(A, C, B) with the output buffer in the MIDDLE
# (output_positions=[1]; inputs A@0 and B@2 map to array_args in order)
# ---------------------------------------------------------------------------
def build_out_middle(N, block=_BLOCK):
    @flyc.kernel
    def k(A: fx.Tensor, C: fx.Tensor, B: fx.Tensor):
        tid = fx.thread_idx.x + fx.block_idx.x * fx.Int32(block)
        ra = buffer_ops.create_buffer_resource(A, max_size=True)
        rc = buffer_ops.create_buffer_resource(C, max_size=True)
        rb = buffer_ops.create_buffer_resource(B, max_size=True)
        a = buffer_ops.buffer_load(ra, tid, vec_width=1, dtype=T.f32)
        b = buffer_ops.buffer_load(rb, tid, vec_width=1, dtype=T.f32)
        buffer_ops.buffer_store(a + b, rc, tid)

    @flyc.jit
    def launcher(A: fx.Tensor, C: fx.Tensor, B: fx.Tensor):
        k(A, C, B).launch(grid=(N // block, 1, 1), block=(block, 1, 1))

    return launcher


def out_middle(a, b):
    N = a.shape[0]
    return _unwrap(
        flydsl_call(
            a,
            b,
            kernel=build_out_middle(N),
            out_shape=jax.ShapeDtypeStruct((N,), jnp.float32),
            output_positions=[1],
        )
    )


# ---------------------------------------------------------------------------
# out_interleaved: launcher(A, C, B, D) with two outputs between the inputs
# (output_positions=[1, 3]; the MXFP8 and SwiGLU ops interleave outputs this way)
# ---------------------------------------------------------------------------
def build_out_interleaved(N, block=_BLOCK):
    @flyc.kernel
    def k(A: fx.Tensor, C: fx.Tensor, B: fx.Tensor, D: fx.Tensor):
        tid = fx.thread_idx.x + fx.block_idx.x * fx.Int32(block)
        ra = buffer_ops.create_buffer_resource(A, max_size=True)
        rc = buffer_ops.create_buffer_resource(C, max_size=True)
        rb = buffer_ops.create_buffer_resource(B, max_size=True)
        rd = buffer_ops.create_buffer_resource(D, max_size=True)
        a = buffer_ops.buffer_load(ra, tid, vec_width=1, dtype=T.f32)
        b = buffer_ops.buffer_load(rb, tid, vec_width=1, dtype=T.f32)
        buffer_ops.buffer_store(a + b, rc, tid)
        buffer_ops.buffer_store(a * b, rd, tid)

    @flyc.jit
    def launcher(A: fx.Tensor, C: fx.Tensor, B: fx.Tensor, D: fx.Tensor):
        k(A, C, B, D).launch(grid=(N // block, 1, 1), block=(block, 1, 1))

    return launcher


def out_interleaved(a, b):
    """Returns [a+b, a*b]; the outputs sit at launcher positions 1 and 3."""
    N = a.shape[0]
    sd = jax.ShapeDtypeStruct((N,), jnp.float32)
    return flydsl_call(a, b, kernel=build_out_interleaved(N), out_shape=[sd, sd], output_positions=[1, 3])


# ---------------------------------------------------------------------------
# bf16_copy: bf16 in -> bf16 out. Exercises non-f32 (2-byte) buffer marshalling
# through the bridge. (Differing in/out dtype -- e.g. int8/fp8 -> bf16 -- is
# covered by the MXFP8 grouped GEMM integration tests; a minimal in-kernel cast is
# not used here because the scalar buffer_load path returns a value without a
# `.to()` method.)
# ---------------------------------------------------------------------------
def build_bf16_copy(N, block=_BLOCK):
    @flyc.kernel
    def k(A: fx.Tensor, C: fx.Tensor):
        tid = fx.thread_idx.x + fx.block_idx.x * fx.Int32(block)
        ra = buffer_ops.create_buffer_resource(A, max_size=True)
        rc = buffer_ops.create_buffer_resource(C, max_size=True)
        a = buffer_ops.buffer_load(ra, tid, vec_width=1, dtype=T.bf16)
        buffer_ops.buffer_store(a, rc, tid)

    @flyc.jit
    def launcher(A: fx.Tensor, C: fx.Tensor):
        k(A, C).launch(grid=(N // block, 1, 1), block=(block, 1, 1))

    return launcher


def bf16_copy(a):
    """bf16 input -> bf16 output (non-f32 buffer marshalling)."""
    N = a.shape[0]
    return _unwrap(
        flydsl_call(
            a,
            kernel=build_bf16_copy(N),
            out_shape=jax.ShapeDtypeStruct((N,), jnp.bfloat16),
        )
    )


# ---------------------------------------------------------------------------
# stream_probe: a launcher declaring buffer + scalar + an explicit fx.Stream,
# purely for _inspect_launcher_layout introspection (mirrors the vendored
# kernels' `stream: fx.Stream = fx.Stream(None)` convention).
# ---------------------------------------------------------------------------
def build_stream_probe(N=_BLOCK, block=_BLOCK):
    @flyc.kernel
    def k(A: fx.Tensor, C: fx.Tensor, alpha: fx.Float32):
        tid = fx.thread_idx.x + fx.block_idx.x * fx.Int32(block)
        ra = buffer_ops.create_buffer_resource(A, max_size=True)
        rc = buffer_ops.create_buffer_resource(C, max_size=True)
        a = buffer_ops.buffer_load(ra, tid, vec_width=1, dtype=T.f32)
        buffer_ops.buffer_store(a * alpha, rc, tid)

    @flyc.jit
    def launcher(
        A: fx.Tensor,
        C: fx.Tensor,
        alpha: fx.Float32,
        stream: fx.Stream = fx.Stream(None),
    ):
        k(A, C, alpha).launch(
            grid=(N // block, 1, 1), block=(block, 1, 1), stream=stream
        )

    return launcher


# ---------------------------------------------------------------------------
# by_name: launcher(A, alpha, bias, D, C) -- a scalar between buffers, a compile-time
# parameter (`bias`, a feature this build compiled out) and an optional buffer (`D`)
# the kernel never reads. Only A, alpha and C matter: C = A * alpha.
# ---------------------------------------------------------------------------
def build_by_name(N, block=_BLOCK):
    @flyc.kernel
    def k(A: fx.Tensor, C: fx.Tensor, alpha: fx.Float32):
        tid = fx.thread_idx.x + fx.block_idx.x * fx.Int32(block)
        ra = buffer_ops.create_buffer_resource(A, max_size=True)
        rc = buffer_ops.create_buffer_resource(C, max_size=True)
        a = buffer_ops.buffer_load(ra, tid, vec_width=1, dtype=T.f32)
        buffer_ops.buffer_store(a * alpha, rc, tid)

    @flyc.jit
    def launcher(A: fx.Tensor, alpha: fx.Float32, bias: fx.Constexpr, D: fx.Tensor, C: fx.Tensor):
        k(A, C, alpha).launch(grid=(N // block, 1, 1), block=(block, 1, 1))

    return launcher

