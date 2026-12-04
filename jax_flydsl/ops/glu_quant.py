# SPDX-License-Identifier: Apache-2.0
"""GLU and MXFP8 dual quantization in one pass over the fc1 output.

The MoE FFN's first matmul emits ``l1 = [gate || up]``. Without this op that is
followed by separate passes over it: the SwiGLU reads and rewrites it, then the
quantizer reads it again to produce the operands the second matmul needs. Each
is a full round trip to HBM for a tensor whose only purpose is to get from one
GEMM to the next.

This op replaces them with the vendored epilogue kernel, which reads ``l1``
once and emits both MXFP8 orientations with the activation (and optionally a
per-row probability) already applied.

It is not fused into the GEMM itself. Upstream measured that as a regression:
keeping the required band live pushes the tile past 128 VGPRs and into scratch,
costing more than the round trip it removes.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jax_flydsl import flydsl_call
from jax_flydsl.ops._ragged import as_i64_bytes, checked_offsets
from jax_flydsl.ops.quantize_mxfp8 import (
    COL_PAD,
    ROW_PAD,
    SCALE_BLOCK,
    _ceil,
    _scale_i32_len,
    col_padded_rows,
    row_padded_rows,
)
from jax_flydsl.device_utils import require_gfx950


def glu_quant_supported(i: int) -> bool:
    """Whether the epilogue covers this interdim.

    Mirrors upstream's predicate minus its ``K`` term, which constrains the GEMM
    phase rather than this one.
    """
    return i > 0 and i % 64 == 0 and i % SCALE_BLOCK == 0


def padded_offsets(group_offsets: jax.Array, align: int) -> jax.Array:
    """``[G + 1]`` starts of each group once every group is padded to ``align``.

    The kernel derives these itself while it runs but, unlike the plain grouped
    quantizer, does not emit them, so the GEMMs downstream get them from here.
    Empty groups pad to zero rows, matching the kernel's align-up.
    """
    sizes = group_offsets[1:] - group_offsets[:-1]
    padded = (sizes + (align - 1)) // align * align
    return jnp.concatenate([jnp.zeros((1,), group_offsets.dtype), jnp.cumsum(padded)])


def glu_quantize_mxfp8(
    l1: jax.Array,
    probs: jax.Array,
    group_offsets: jax.Array,
    *,
    activation: str = "silu",
    clamp_limit: float | None = None,
    out_dtype=jnp.float8_e4m3fn,
):
    """Apply the GLU to ``l1`` and quantize the result both ways.

    Args:
        l1: ``[total_M, 2 * I]`` bf16 or fp16, gate and up concatenated along the
            last axis, exactly as a fused gate/up grouped GEMM writes them.
        probs: ``[total_M]`` float32 per-row multiplier folded into the product.
            Pass ones to leave the router weights to the caller's combine.
        group_offsets: ``[G + 1]`` ints, the first row of each expert.
        activation: ``"silu"`` or ``"gelu"``.
        clamp_limit: optional clamp, ``min(gate, L)`` and ``clip(up, -L, L)``,
            applied before the activation -- DeepSeek V4's bound.
        out_dtype: ``jnp.float8_e4m3fn`` or ``jnp.float8_e5m2``.

    Returns:
        The same dict as :func:`jax_flydsl.ops.quantize_mxfp8.quantize_mxfp8_grouped`:
        ``row`` ``[M_pad_row, I_pad]`` blocked along I with ``row_scale`` and
        ``row_offsets``, and ``col`` ``[I, M_pad_col]`` blocked along M with
        ``col_scale`` and ``col_offsets``. Scales stay dword-packed.
    """
    from jax_flydsl.kernels.grouped_gemm.glu_epilogue_helper import SUPPORTED_ACTIVATIONS
    from jax_flydsl.kernels.quantize.mxfp8_glu_quant_kernel import _compile_grouped_glu_qdual
    from jax_flydsl.kernels.quantize.quantize_mxfp8 import in_elt
    require_gfx950("glu_quantize_mxfp8")

    # The kernel treats any name but "silu" as GELU, so a typo would run the wrong function.
    if activation not in SUPPORTED_ACTIVATIONS:
        raise ValueError(
            f"glu_quantize_mxfp8: activation must be one of {SUPPORTED_ACTIVATIONS}, got {activation!r}"
        )
    if l1.ndim != 2:
        raise ValueError(f"glu_quantize_mxfp8: l1 must be 2D [total_M, 2*I], got {l1.shape}")
    if l1.dtype not in (jnp.bfloat16, jnp.float16):
        raise ValueError(f"glu_quantize_mxfp8: l1 must be bf16 or fp16, got {l1.dtype}")
    if out_dtype not in (jnp.float8_e4m3fn, jnp.float8_e5m2):
        raise ValueError(f"glu_quantize_mxfp8: out_dtype must be an fp8 dtype, got {out_dtype}")
    group_offsets = checked_offsets("glu_quantize_mxfp8", group_offsets, None, l1.shape[0])

    total_m, n2 = l1.shape
    if n2 % 2:
        raise ValueError(f"glu_quantize_mxfp8: l1's width must be even (gate||up), got {n2}")
    i = n2 // 2
    if not glu_quant_supported(i):
        raise ValueError(f"glu_quantize_mxfp8: interdim I={i} is outside the kernel's coverage")
    if probs.shape != (total_m,):
        raise ValueError(f"glu_quantize_mxfp8: probs must be [{total_m}], got {probs.shape}")

    g = group_offsets.shape[0] - 1
    i_pad = _ceil(i, COL_PAD)
    m_pad_row = row_padded_rows(total_m, g)
    m_pad_col = col_padded_rows(total_m, g)

    launcher = _compile_grouped_glu_qdual(
        i,
        g,
        m_pad_row,
        m_pad_col,
        out_fp8="e5m2" if out_dtype == jnp.float8_e5m2 else "e4m3",
        activation=activation,
        clamp_limit=clamp_limit,
        elt=in_elt(l1.dtype),
    )

    # Buffers are X, P, Qr, ASp, AtQd, AtSp, GO: two real inputs plus the
    # offsets, and four outputs.
    row, row_scale, col, col_scale = flydsl_call(
        l1.reshape(-1),
        probs.astype(jnp.float32).reshape(-1),
        as_i64_bytes(group_offsets),
        kernel=launcher,
        out_shape=[
            jax.ShapeDtypeStruct((m_pad_row * i_pad,), out_dtype),
            jax.ShapeDtypeStruct((_scale_i32_len(m_pad_row, i_pad),), jnp.int32),
            jax.ShapeDtypeStruct((i * m_pad_col,), out_dtype),
            jax.ShapeDtypeStruct((_scale_i32_len(i, m_pad_col),), jnp.int32),
        ],
        output_positions=[2, 3, 4, 5],
    )
    return {
        "row": row.reshape(m_pad_row, i_pad),
        "row_scale": row_scale,
        "row_offsets": padded_offsets(group_offsets, ROW_PAD),
        "col": col.reshape(i, m_pad_col),
        "col_scale": col_scale,
        "col_offsets": padded_offsets(group_offsets, COL_PAD),
    }
