# SPDX-License-Identifier: Apache-2.0
"""SwiGLU activation from JAX, differentiable, with an optional per-row scale.

The kernel consumes the fused ``[gate || up]`` output of the first MoE GEMM and
writes only the activated half::

    x[M, 2I]  ->  act[M, I] = silu(clamp(gate)) * clamp(up) * scale[M]

``scale`` is the routing weight. Folding it in here rather than multiplying
afterwards is what makes the op worth fusing: the backward pass reduces its
gradient over the row while the row's activations are still in registers, so
the routing-weight gradient costs no extra pass over memory.

Both halves are clamped to +/-``ACTIVATION_CLAMP`` before the activation. That
is part of the op, not an implementation detail: it bounds the fp8 range of the
downstream GEMM, and the backward pass masks gradients on clamped elements, so
``swiglu`` is genuinely not the same function as an unclamped SwiGLU. The
reference in the tests clamps too.

Shapes are constrained by how the kernel walks memory. ``M`` must be a whole
number of ``ROW_BLOCK`` row blocks, because the row count reaches the kernel as
a block count and its buffer descriptors are built with bounds checking off, so
a partial block would read and write past the end of the tensor rather than
being clipped. ``I`` must be a multiple of ``VEC``, the width of the vectorised
load.
"""

import jax
import jax.numpy as jnp

from jax_flydsl import flydsl_call
from jax_flydsl.device_utils import require_gfx950

# Both from the kernel: the pool-block granularity M is quantised to, and the
# per-thread vector width I is quantised to.
ROW_BLOCK = 256
VEC = 8

ACTIVATION_CLAMP = 10.0

def _unused() -> jax.Array:
    """Stands in for a buffer the kernel was compiled not to touch.

    It still has to be passed, because every launcher parameter needs an
    argument, but the kernel never builds a descriptor for it, so one element is
    enough.
    """
    return jnp.zeros((1,), jnp.float32)


def _check(name: str, x: jax.Array, scale: jax.Array | None):
    if x.ndim != 2:
        raise ValueError(f"{name}: x must be 2D [M, 2I], got {x.shape}")
    if x.dtype != jnp.bfloat16:
        raise ValueError(f"{name}: x must be bfloat16, got {x.dtype}")
    m, two_i = x.shape
    if two_i % 2 != 0:
        raise ValueError(f"{name}: x last dim is gate||up and must be even, got {two_i}")
    i = two_i // 2
    if i % VEC != 0:
        raise ValueError(f"{name}: I={i} must be a multiple of {VEC}")
    if m % ROW_BLOCK != 0:
        raise ValueError(f"{name}: M={m} must be a multiple of {ROW_BLOCK}")
    if scale is not None:
        if scale.shape != (m,):
            raise ValueError(f"{name}: scale must be [M]={(m,)}, got {scale.shape}")
        if scale.dtype != jnp.float32:
            raise ValueError(f"{name}: scale must be float32, got {scale.dtype}")
    return m, i


def _row_blocks(m: int) -> jax.Array:
    """The kernel reads its row count as a device-side count of row blocks."""
    return jnp.full((1,), m // ROW_BLOCK, jnp.int32)


def swiglu_forward(x: jax.Array, scale: jax.Array | None = None) -> jax.Array:
    """``act[M,I] = silu(clamp(gate)) * clamp(up)``, times ``scale[M]`` if given."""
    from jax_flydsl.kernels.swiglu import compile_swiglu
    require_gfx950("swiglu_forward")

    m, i = _check("swiglu_forward", x, scale)
    launcher = compile_swiglu(I=i, with_scale=scale is not None)
    act = flydsl_call(
        x.reshape(-1),
        _unused() if scale is None else scale,
        _row_blocks(m),
        kernel=launcher,
        out_shape=jax.ShapeDtypeStruct((m * i,), jnp.bfloat16),
        output_positions=[1],
    )
    return act.reshape(m, i)


def swiglu_backward(
    dact: jax.Array,
    x: jax.Array,
    scale: jax.Array | None = None,
    *,
    return_gate: bool = False,
    return_act_w: bool = False,
):
    """Gradients of :func:`swiglu_forward`, recomputed from ``x`` rather than saved.

    Returns ``dx[M,2I]``, then ``grad_scale[M]`` if ``return_gate``, then
    ``act_w[M,I]`` if ``return_act_w``. The latter two both need ``scale``.
    """
    from jax_flydsl.kernels.swiglu import compile_swiglu_bwd
    require_gfx950("swiglu_backward")

    m, i = _check("swiglu_backward", x, scale)
    if dact.shape != (m, i):
        raise ValueError(f"swiglu_backward: dact must be [M,I]={(m, i)}, got {dact.shape}")
    if dact.dtype != jnp.bfloat16:
        raise ValueError(f"swiglu_backward: dact must be bfloat16, got {dact.dtype}")
    if (return_gate or return_act_w) and scale is None:
        raise ValueError(
            "swiglu_backward: return_gate and return_act_w both need scale, "
            "one to differentiate it and one to reapply it"
        )

    launcher = compile_swiglu_bwd(
        I=i,
        with_scale=scale is not None,
        with_gate=return_gate,
        with_act_w=return_act_w,
    )

    # Buffer order is DACT, ACC1, DACC1, SCALE, NUM_TILE_BLOCKS, GRAD_GATE,
    # ACT_W. Every slot has to be filled; the ones this call did not ask for are
    # passed as inputs pointing at the dummy instead of as outputs, so XLA does
    # not allocate a full-size buffer for a result nobody reads.
    out_shape = [jax.ShapeDtypeStruct((m * 2 * i,), jnp.bfloat16)]
    output_positions = [2]
    trailing = []
    if return_gate:
        out_shape.append(jax.ShapeDtypeStruct((m,), jnp.float32))
        output_positions.append(5)
    else:
        trailing.append(_unused())
    if return_act_w:
        out_shape.append(jax.ShapeDtypeStruct((m * i,), jnp.bfloat16))
        output_positions.append(6)
    else:
        trailing.append(_unused())

    outs = flydsl_call(
        dact.reshape(-1),
        x.reshape(-1),
        _unused() if scale is None else scale,
        _row_blocks(m),
        *trailing,
        kernel=launcher,
        out_shape=out_shape,
        output_positions=output_positions,
    )

    results = [outs[0].reshape(m, 2 * i)]
    if return_gate:
        results.append(outs[len(results)])
    if return_act_w:
        results.append(outs[len(results)].reshape(m, i))
    return results[0] if len(results) == 1 else tuple(results)


@jax.custom_vjp
def swiglu(x: jax.Array, scale: jax.Array | None = None) -> jax.Array:
    """Differentiable SwiGLU over ``x[M,2I]`` with optional row scale ``scale[M]``.

    Differentiates with respect to both arguments. Nothing is saved beyond the
    inputs: the backward kernel recomputes the activation from ``x``, which is
    live anyway as the first GEMM's output.
    """
    return swiglu_forward(x, scale)


def _swiglu_fwd(x, scale):
    return swiglu_forward(x, scale), (x, scale)


def _swiglu_bwd(res, dact):
    x, scale = res
    if scale is None:
        return swiglu_backward(dact, x, None), None
    dx, dscale = swiglu_backward(dact, x, scale, return_gate=True)
    return dx, dscale


swiglu.defvjp(_swiglu_fwd, _swiglu_bwd)
