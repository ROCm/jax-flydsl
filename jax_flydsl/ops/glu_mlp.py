# SPDX-License-Identifier: Apache-2.0
"""Differentiable ``down(glu(l1))`` for a MoE FFN, through MXFP8.

The plain path runs the second expert matmul as ``grouped_gemm_mxfp8(glu(l1),
w_down)``: the GLU materializes an intermediate in the activation dtype, and the
op then quantizes that intermediate in a separate pass. Here the GLU and both
quantizations come out of one kernel reading ``l1`` once, and the result goes
straight to the down GEMM.

The backward mirrors :func:`jax_flydsl.ops.grouped_gemm_mxfp8.grouped_gemm_mxfp8`
for the matmul -- same dgrad and wgrad kernels, same residual layout -- then
takes the GLU's own derivative in JAX. dGLU is elementwise on ``[M, 2I]`` and
cheap next to either GEMM; upstream's fused dGLU epilogue, which also reduces
the router-probability gradient, is not vendored.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp

from jax_flydsl.ops.glu_quant import glu_quantize_mxfp8
from jax_flydsl.ops.grouped_gemm_mxfp8 import (
    _check_operands,
    _empty_cotangent,
    grouped_gemm_mxfp8_nt,
    grouped_gemm_mxfp8_wgrad,
)
from jax_flydsl.ops.quantize_mxfp8 import quantize_mxfp8_grouped, quantize_mxfp8_weights


def glu_reference(l1: jax.Array, clamp_limit: float | None) -> jax.Array:
    """``silu(gate) * up`` on ``l1 = [gate || up]``, with the optional V4 clamp.

    Written the way MaxText's ``apply_ffn_activation`` writes it -- ``jnp.clip``
    on both halves -- so its derivative, straight-through masks included, is the
    one the unfused path would have taken. Evaluated in fp32 and cast back.
    """
    i = l1.shape[1] // 2
    gate = l1[:, :i].astype(jnp.float32)
    up = l1[:, i:].astype(jnp.float32)
    if clamp_limit is not None:
        gate = jnp.clip(gate, None, clamp_limit)
        up = jnp.clip(up, -clamp_limit, clamp_limit)
    return (jax.nn.silu(gate) * up).astype(l1.dtype)


def _forward(l1, b, group_offsets, clamp_limit):
    if l1.ndim != 2 or l1.shape[1] % 2:
        raise ValueError(f"grouped_glu_down_mxfp8: l1 must be [total_M, 2*I], got {l1.shape}")
    total_m, i = l1.shape[0], l1.shape[1] // 2
    # Validate the matmul as if the GLU output existed; it never does in HBM.
    _check_operands(jax.ShapeDtypeStruct((total_m, i), l1.dtype), b, group_offsets)

    # The router weights stay with the caller's combine, so the kernel's
    # per-row multiplier is left at one.
    ones = jnp.ones((total_m,), jnp.float32)
    qh = glu_quantize_mxfp8(l1, ones, group_offsets, clamp_limit=clamp_limit)
    b_row, b_row_scale, b_col, b_col_scale = quantize_mxfp8_weights(b, jnp.float8_e4m3fn)

    out = grouped_gemm_mxfp8_nt(
        qh["row"],
        qh["row_scale"],
        b_row,
        b_row_scale,
        qh["row_offsets"],
        group_offsets_out=group_offsets,
        out_dtype=l1.dtype,
    )[:total_m]

    # ``l1`` is kept rather than the GLU output because the GLU's derivative
    # needs the pre-activation gate and up, and those are exactly ``l1``.
    residuals = (l1, qh["col"], qh["col_scale"], b_col, b_col_scale, group_offsets, total_m)
    return out, residuals


@functools.partial(jax.custom_vjp, nondiff_argnums=(3,))
def grouped_glu_down_mxfp8(
    l1: jax.Array,
    b: jax.Array,
    group_offsets: jax.Array,
    clamp_limit: float | None = None,
) -> jax.Array:
    """Per-expert ``out[rows_g] = glu(l1[rows_g]) @ b[g]`` through MXFP8.

    Args:
        l1: ``[total_M, 2 * I]`` bf16 or fp16, ``[gate || up]`` stacked by
            expert, as a fused gate/up grouped GEMM writes it.
        b: ``[G, I, N]`` down-projection weights, contraction-first, same dtype.
        group_offsets: ``[G + 1]`` tight offsets; ``group_offsets[-1]`` must
            equal ``total_M``, as for ``grouped_gemm_mxfp8``.
        clamp_limit: DeepSeek V4's activation bound, or None. Static.

    Returns:
        ``[total_M, N]`` in the dtype of ``l1``.
    """
    return _forward(l1, b, group_offsets, clamp_limit)[0]


def _grouped_glu_down_fwd(l1, b, group_offsets, clamp_limit):
    return _forward(l1, b, group_offsets, clamp_limit)


def _grouped_glu_down_bwd(clamp_limit, residuals, dout):
    l1, h_col, h_col_scale, b_col, b_col_scale, group_offsets, total_m = residuals

    qd = quantize_mxfp8_grouped(dout, group_offsets, out_dtype=jnp.float8_e5m2)

    # Gradient at the GLU output: the same dgrad the plain op computes.
    grad_h = grouped_gemm_mxfp8_nt(
        qd["row"],
        qd["row_scale"],
        b_col,
        b_col_scale,
        qd["row_offsets"],
        group_offsets_out=group_offsets,
        out_dtype=dout.dtype,
    )[:total_m]

    # wgrad reads the GLU output colwise. The epilogue emitted it in the same
    # col-128 layout the dout quantizer uses, so the two share col_offsets.
    grad_b = grouped_gemm_mxfp8_wgrad(
        h_col,
        h_col_scale,
        qd["col"],
        qd["col_scale"],
        qd["col_offsets"],
        out_dtype=dout.dtype,
    )

    _, glu_vjp = jax.vjp(lambda x: glu_reference(x, clamp_limit), l1)
    (grad_l1,) = glu_vjp(grad_h.astype(l1.dtype))
    return grad_l1, grad_b, _empty_cotangent(group_offsets)


grouped_glu_down_mxfp8.defvjp(_grouped_glu_down_fwd, _grouped_glu_down_bwd)
