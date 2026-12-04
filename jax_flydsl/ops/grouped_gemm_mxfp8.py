# SPDX-License-Identifier: Apache-2.0
"""Grouped MXFP8 GEMMs: the two shapes a MoE training step contracts in.

Both take operands already quantized to MXFP8 -- fp8 payload plus one E8M0 scale
per aligned block of 32 along the reduction axis -- and unpack the scales onto
the MFMA's scaled-matmul path, so the block scaling costs nothing beyond the
scale loads themselves.

The two differ in which axis is ragged. In ``nt`` the contraction K is a fixed
weight dim and the *rows* are ragged: each expert owns a slice of the token
stack, and the kernel reads the slice bounds off the device. That covers the
forward (tokens @ weights) and the data gradient. In ``wgrad`` it is the other
way around: the free dims are the weight shape and the *contraction* is the
per-expert token count, so K itself varies per group while the grid stays fixed.

Each launcher is really two kernels. The first rearranges the E8M0 scales into
the order the MFMA wants and parks them in ``a_sp``/``b_sp``; the second runs the
GEMM against that. Those two buffers are pure scratch -- written and consumed
within a single call -- but the kernel reads and writes them, so they cannot be
elided. They come back as outputs that every caller here drops on the floor,
which is how a kernel-owned workspace has to be spelled under XLA: buffers are
allocated by the runtime, and a custom call has no other way to ask for one.

Both launchers take operands that are already fp8. ``grouped_gemm_mxfp8`` at the
bottom of the file is the op a model actually calls: it puts the quantizer in
front of them and a ``custom_vjp`` around the pair, so a training step's three
GEMMs -- forward, data gradient, weight gradient -- come out of these two
launchers between them.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np

from jax_flydsl import flydsl_call
from jax_flydsl.ops._ragged import as_i64_bytes, checked_offsets, zero_outside
from jax_flydsl.ops.quantize_mxfp8 import quantize_mxfp8_grouped, quantize_mxfp8_weights
from jax_flydsl.device_utils import require_gfx950

# One E8M0 scale per 32 elements, fixed by the MX format.
SCALE_BLOCK = 32

# The contraction is tiled by 128, so both the NT kernel's K and the wgrad's
# per-group token count have to land on that boundary.
BLOCK_K = 128

_FP8_DTYPES = (jnp.float8_e4m3fn, jnp.float8_e5m2)


def _as_i8(x: jax.Array) -> jax.Array:
    """Reinterpret an fp8 buffer as the int8 the kernel declares."""
    return jax.lax.bitcast_convert_type(x, jnp.int8).reshape(-1)


def _packed_scale_len(free: int, contract: int) -> int:
    """int32 words holding an E8M0 scale of logical shape ``[free, contract//32]``."""
    n_blocks = free * (contract // SCALE_BLOCK)
    if n_blocks % 4:
        raise ValueError(
            f"MXFP8 GEMM: scale block count {n_blocks} must be a multiple of 4 to "
            f"pack into int32 words"
        )
    return n_blocks // 4


def _check_scale(name: str, scale: jax.Array, free: int, contract: int) -> None:
    want = _packed_scale_len(free, contract)
    got = scale.size
    if scale.dtype != jnp.int32:
        raise ValueError(f"MXFP8 GEMM: {name} must be dword-packed int32, got {scale.dtype}")
    if got != want:
        raise ValueError(
            f"MXFP8 GEMM: {name} has {got} int32 words, expected {want} for a "
            f"[{free}, {contract // SCALE_BLOCK}] E8M0 scale"
        )


def _check_nt(name, a, a_scale, b, b_scale, group_offsets, group_offsets_out, out_dtype):
    """Validate NT GEMM operands; return ``(M_pad, K, G, N, group_offsets, group_offsets_out)``."""
    if a.ndim != 2:
        raise ValueError(f"{name}: a must be 2D [M_pad, K], got {a.shape}")
    if b.ndim != 3:
        raise ValueError(f"{name}: b must be 3D [G, N, K], got {b.shape}")
    if a.dtype not in _FP8_DTYPES or b.dtype not in _FP8_DTYPES:
        raise ValueError(
            f"{name}: operands must be fp8, got {a.dtype} and {b.dtype}"
        )
    if out_dtype not in (jnp.bfloat16, jnp.float16):
        raise ValueError(f"{name}: out_dtype must be bf16 or fp16, got {out_dtype}")

    m_pad, k = a.shape
    g, n, k_b = b.shape
    if k_b != k:
        raise ValueError(
            f"{name}: a and b must share K, got {k} and {k_b}"
        )
    if k % BLOCK_K or k < 2 * BLOCK_K:
        raise ValueError(
            f"{name}: K={k} must be a multiple of {BLOCK_K} and at least "
            f"{2 * BLOCK_K}"
        )
    group_offsets = checked_offsets(name, group_offsets, g, m_pad)
    group_offsets_out = (
        group_offsets if group_offsets_out is None else checked_offsets(name, group_offsets_out, g, m_pad)
    )
    _check_scale("a_scale", a_scale, m_pad, k)
    _check_scale("b_scale", b_scale, g * n, k)
    return m_pad, k, g, n, group_offsets, group_offsets_out


def grouped_gemm_mxfp8_nt(
    a: jax.Array,
    a_scale: jax.Array,
    b: jax.Array,
    b_scale: jax.Array,
    group_offsets: jax.Array,
    *,
    group_offsets_out: jax.Array | None = None,
    out_dtype=jnp.bfloat16,
) -> jax.Array:
    """Per-expert ``C[rows_g] = a[rows_g] @ b[g].T`` in MXFP8.

    Args:
        a: ``[M_pad, K]`` fp8, every expert's tokens stacked and padded. This is
            the quantizer's ``row`` output.
        a_scale: dword-packed E8M0 for ``a``, logically ``[M_pad, K // 32]``.
        b: ``[G, N, K]`` fp8 weights, one matrix per expert.
        b_scale: dword-packed E8M0 for ``b``, logically ``[G * N, K // 32]``.
        group_offsets: ``[G + 1]`` ints, the first *padded* row of each expert.
            Must be the quantizer's ``row_offsets``, not the offsets fed into it.
        group_offsets_out: ``[G + 1]`` ints, where to write each expert's rows.
            Defaults to ``group_offsets``, i.e. write in the padded read layout.
        out_dtype: ``jnp.bfloat16`` (default) or ``jnp.float16``.

    Returns:
        ``[M_pad, N]`` in ``out_dtype``.
    """
    from jax_flydsl.kernels.grouped_gemm.grouped_gemm_mxfp8 import compile_grouped_mxfp8_nt, nt_workspace
    require_gfx950("grouped_gemm_mxfp8_nt")

    m_pad, k, g, n, group_offsets, group_offsets_out = _check_nt(
        "grouped_gemm_mxfp8_nt", a, a_scale, b, b_scale, group_offsets, group_offsets_out, out_dtype
    )

    ws = nt_workspace(m_pad, n, k, g)
    launcher = compile_grouped_mxfp8_nt(
        k,
        g,
        n,
        e5m2_a=a.dtype == jnp.float8_e5m2,
        e5m2_b=b.dtype == jnp.float8_e5m2,
        out_fp16=out_dtype == jnp.float16,
    )

    # Buffers are a8, b8, C, a_raw, b_raw, a_sp, b_sp, group_offs, group_offs_out.
    # C and the two scale-preshuffle scratch slabs are the outputs.
    c, _a_sp, _b_sp = flydsl_call(
        _as_i8(a),
        _as_i8(b),
        a_scale.reshape(-1),
        b_scale.reshape(-1),
        as_i64_bytes(group_offsets),
        as_i64_bytes(group_offsets_out),
        kernel=launcher,
        out_shape=[
            jax.ShapeDtypeStruct((m_pad * n,), out_dtype),
            jax.ShapeDtypeStruct((ws["a_sp_len"],), jnp.int32),
            jax.ShapeDtypeStruct((ws["b_sp_len"],), jnp.int32),
        ],
        scalars={
            "c_m_pad": m_pad,
            "c_scale_rows": ws["a_ngrp"] * 64,
            "c_n": n,
            "a_blocks": ws["a_blocks"],
            "a_ngrp": ws["a_ngrp"],
            "grid_upper": ws["grid_upper"],
        },
        output_positions=[2, 5, 6],
    )
    return zero_outside(c.reshape(m_pad, n), group_offsets_out)


def grouped_gemm_mxfp8_nt_glu(
    a: jax.Array,
    a_scale: jax.Array,
    b: jax.Array,
    b_scale: jax.Array,
    group_offsets: jax.Array,
    *,
    group_offsets_out: jax.Array | None = None,
    out_dtype=jnp.bfloat16,
    clamp_limit: float | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``silu(gate) * up`` from one NT GEMM, plus the two pre-activations.

    ``b`` is ``[G, 2I, K]`` fp8 with N packed as ``[gate_128 | up_128 | ...]``.
    The kernel contracts that width. It stores the ``I``-wide product and the
    unclamped gate and up, each ``[M, I]``. The backward reads those two
    instead of replaying the GEMM.
    """
    from jax_flydsl.kernels.grouped_gemm.grouped_gemm_mxfp8 import compile_grouped_mxfp8_nt, nt_workspace
    require_gfx950("grouped_gemm_mxfp8_nt_glu")

    m_pad, k, g, n_packed, group_offsets, group_offsets_out = _check_nt(
        "grouped_gemm_mxfp8_nt_glu", a, a_scale, b, b_scale, group_offsets, group_offsets_out, out_dtype
    )
    if n_packed % 256:
        raise ValueError(
            f"grouped_gemm_mxfp8_nt_glu: packed N={n_packed} must be a multiple of 256"
        )
    out_n = n_packed // 2

    ws = nt_workspace(m_pad, n_packed, k, g)
    launcher = compile_grouped_mxfp8_nt(
        k,
        g,
        n_packed,
        e5m2_a=a.dtype == jnp.float8_e5m2,
        e5m2_b=b.dtype == jnp.float8_e5m2,
        out_fp16=out_dtype == jnp.float16,
        glu_pair=True,
        clamp_limit=clamp_limit,
    )
    c, _a_sp, _b_sp, gate, up = flydsl_call(
        _as_i8(a),
        _as_i8(b),
        a_scale.reshape(-1),
        b_scale.reshape(-1),
        as_i64_bytes(group_offsets),
        as_i64_bytes(group_offsets_out),
        kernel=launcher,
        out_shape=[
            jax.ShapeDtypeStruct((m_pad * out_n,), out_dtype),
            jax.ShapeDtypeStruct((ws["a_sp_len"],), jnp.int32),
            jax.ShapeDtypeStruct((ws["b_sp_len"],), jnp.int32),
            jax.ShapeDtypeStruct((m_pad * out_n,), out_dtype),
            jax.ShapeDtypeStruct((m_pad * out_n,), out_dtype),
        ],
        scalars={
            "c_m_pad": m_pad,
            "c_scale_rows": ws["a_ngrp"] * 64,
            "c_n": n_packed,
            "a_blocks": ws["a_blocks"],
            "a_ngrp": ws["a_ngrp"],
            "grid_upper": ws["grid_upper"],
        },
        output_positions=[2, 5, 6, 9, 10],
    )
    return tuple(zero_outside(x.reshape(m_pad, out_n), group_offsets_out) for x in (c, gate, up))


def grouped_gemm_mxfp8_wgrad(
    lhs: jax.Array,
    lhs_scale: jax.Array,
    rhs: jax.Array,
    rhs_scale: jax.Array,
    group_offsets: jax.Array,
    *,
    out_dtype=jnp.bfloat16,
) -> jax.Array:
    """Per-expert ``C[g] = lhs[:, rows_g] @ rhs[:, rows_g].T`` in MXFP8.

    The weight gradient: both operands are indexed by token along their second
    axis, and that axis is the contraction, so each expert reduces over only its
    own tokens. Feed it the quantizer's ``col`` outputs, which are already
    transposed into this orientation and blocked along M.

    Args:
        lhs: ``[OUT_M, M_total]`` fp8.
        lhs_scale: dword-packed E8M0 for ``lhs``, logically ``[OUT_M, M_total // 32]``.
        rhs: ``[OUT_N, M_total]`` fp8.
        rhs_scale: dword-packed E8M0 for ``rhs``, logically ``[OUT_N, M_total // 32]``.
        group_offsets: ``[G + 1]`` ints, each expert's first *padded* token. Must
            be the quantizer's ``col_offsets``, which use a different padding
            granularity than the row ones.
        out_dtype: ``jnp.bfloat16`` (default) or ``jnp.float16``.

    Returns:
        ``[G, OUT_M, OUT_N]`` in ``out_dtype``.
    """
    from jax_flydsl.kernels.grouped_gemm.grouped_gemm_mxfp8 import (
        compile_grouped_mxfp8_wgrad,
        wgrad_workspace,
    )
    require_gfx950("grouped_gemm_mxfp8_wgrad")

    if lhs.ndim != 2 or rhs.ndim != 2:
        raise ValueError(
            f"grouped_gemm_mxfp8_wgrad: operands must be 2D, got {lhs.shape} and {rhs.shape}"
        )
    if lhs.dtype not in _FP8_DTYPES or rhs.dtype not in _FP8_DTYPES:
        raise ValueError(
            f"grouped_gemm_mxfp8_wgrad: operands must be fp8, got {lhs.dtype} and {rhs.dtype}"
        )
    if out_dtype not in (jnp.bfloat16, jnp.float16):
        raise ValueError(
            f"grouped_gemm_mxfp8_wgrad: out_dtype must be bf16 or fp16, got {out_dtype}"
        )

    out_m, m_total = lhs.shape
    out_n, m_total_b = rhs.shape
    if m_total_b != m_total:
        raise ValueError(
            f"grouped_gemm_mxfp8_wgrad: lhs and rhs must share the token (contracted) "
            f"dim, got {m_total} and {m_total_b}"
        )
    if m_total % BLOCK_K:
        raise ValueError(
            f"grouped_gemm_mxfp8_wgrad: M_total={m_total} must be a multiple of {BLOCK_K}"
        )
    group_offsets = checked_offsets("grouped_gemm_mxfp8_wgrad", group_offsets, None, m_total)
    _check_scale("lhs_scale", lhs_scale, out_m, m_total)
    _check_scale("rhs_scale", rhs_scale, out_n, m_total)

    g = group_offsets.shape[0] - 1
    ws = wgrad_workspace(out_m, out_n, m_total)
    launcher = compile_grouped_mxfp8_wgrad(
        out_m,
        out_n,
        g,
        e5m2_a=lhs.dtype == jnp.float8_e5m2,
        e5m2_b=rhs.dtype == jnp.float8_e5m2,
        out_fp16=out_dtype == jnp.float16,
    )

    # Buffers are a8, b8, C, a_raw, b_raw, a_sp, b_sp, group_offs; same output
    # trio as the NT path, minus the separate write-offset table.
    c, _a_sp, _b_sp = flydsl_call(
        _as_i8(lhs),
        _as_i8(rhs),
        lhs_scale.reshape(-1),
        rhs_scale.reshape(-1),
        as_i64_bytes(group_offsets),
        kernel=launcher,
        out_shape=[
            jax.ShapeDtypeStruct((g * out_m * out_n,), out_dtype),
            jax.ShapeDtypeStruct((ws["a_sp_len"],), jnp.int32),
            jax.ShapeDtypeStruct((ws["b_sp_len"],), jnp.int32),
        ],
        scalars={
            "m_total": m_total,
            "k128": ws["k128"],
            "n_kt": ws["n_kt"],
            "a_blocks": ws["a_blocks"],
            "pre_grid": ws["pre_grid"],
        },
        output_positions=[2, 5, 6],
    )
    return c.reshape(g, out_m, out_n)


# --------------------------------------------------------------------------- #
# Differentiable op
# --------------------------------------------------------------------------- #


def _check_operands(a: jax.Array, b: jax.Array, group_offsets: jax.Array):
    if a.ndim != 2:
        raise ValueError(f"grouped_gemm_mxfp8: a must be 2D [total_M, K], got {a.shape}")
    if b.ndim != 3:
        raise ValueError(f"grouped_gemm_mxfp8: b must be 3D [G, K, N], got {b.shape}")
    if a.dtype not in (jnp.bfloat16, jnp.float16) or b.dtype != a.dtype:
        raise ValueError(
            f"grouped_gemm_mxfp8: a and b must both be bf16 or both fp16, got "
            f"{a.dtype} and {b.dtype}"
        )

    total_m, k = a.shape
    g, k_b, n = b.shape
    if k_b != k:
        raise ValueError(f"grouped_gemm_mxfp8: a and b must share K, got {k} and {k_b}")
    # K is the forward's contraction and N is the data gradient's, so both have
    # to satisfy what the NT kernel asks of a contraction.
    for name, dim in (("K", k), ("N", n)):
        if dim % BLOCK_K or dim < 2 * BLOCK_K:
            raise ValueError(
                f"grouped_gemm_mxfp8: {name}={dim} must be a multiple of {BLOCK_K} and "
                f"at least {2 * BLOCK_K}, because both K and N are contracted somewhere "
                f"in the step"
            )
    checked_offsets("grouped_gemm_mxfp8", group_offsets, g, total_m)  # shape and dtype; the kernels clamp
    return total_m


def _empty_cotangent(x: jax.Array) -> np.ndarray:
    """The zero-sized tangent JAX expects for an integer-valued input."""
    return np.zeros(x.shape, jax.dtypes.float0)


def _nt_with_quantized_a(qa, b, group_offsets, out_dtype, total_m):
    """One NT GEMM against an activation quantized by the caller.

    The weight is still quantized here: gate and up share ``x`` but not ``b``.
    """
    # Only the rowwise half is read below, and the colwise half is pure JAX, so
    # a forward that is never differentiated gets it eliminated rather than
    # paying for a quantization it will not use.
    b_row, b_row_scale, b_col, b_col_scale = quantize_mxfp8_weights(b, jnp.float8_e4m3fn)

    # Reading the padded layout but writing through the tight offsets is what
    # gets the caller back a dense result: the buffer is allocated for the
    # padded rows, the kernel packs the groups against each other, and the tail
    # past total_M is the padding, dropped here.
    out = grouped_gemm_mxfp8_nt(
        qa["row"],
        qa["row_scale"],
        b_row,
        b_row_scale,
        qa["row_offsets"],
        group_offsets_out=group_offsets,
        out_dtype=out_dtype,
    )[:total_m]
    return out, b_col, b_col_scale


def _backward_from_quant(a_col, a_col_scale, b_col, b_col_scale, group_offsets, total_m, dout):
    """dgrad and wgrad for one weight, given the activation's colwise quant."""
    qd = quantize_mxfp8_grouped(dout, group_offsets, out_dtype=jnp.float8_e5m2)
    grad_a = grouped_gemm_mxfp8_nt(
        qd["row"],
        qd["row_scale"],
        b_col,
        b_col_scale,
        qd["row_offsets"],
        group_offsets_out=group_offsets,
        out_dtype=dout.dtype,
    )[:total_m]
    grad_b = grouped_gemm_mxfp8_wgrad(
        a_col,
        a_col_scale,
        qd["col"],
        qd["col_scale"],
        qd["col_offsets"],
        out_dtype=dout.dtype,
    )
    return grad_a, grad_b


def _forward(a: jax.Array, b: jax.Array, group_offsets: jax.Array):
    total_m = _check_operands(a, b, group_offsets)

    qa = quantize_mxfp8_grouped(a, group_offsets)
    out, b_col, b_col_scale = _nt_with_quantized_a(qa, b, group_offsets, a.dtype, total_m)

    # Only the colwise halves survive: the gradients contract over tokens, and
    # the rowwise halves the forward just consumed are blocked the wrong way for
    # that. They cost nothing extra to keep -- the quantizer emitted both from
    # one pass over the input.
    residuals = (qa["col"], qa["col_scale"], b_col, b_col_scale, group_offsets, total_m)
    return out, residuals


@jax.custom_vjp
def grouped_gemm_mxfp8(
    a: jax.Array,
    b: jax.Array,
    group_offsets: jax.Array,
) -> jax.Array:
    """Differentiable per-expert ``out[rows_g] = a[rows_g] @ b[g]`` through MXFP8.

    Takes and returns unquantized tensors: the quantization is internal to the
    op, in both directions, which is the only way the block scales can be chosen
    against the values actually being multiplied. Activations and weights go to
    E4M3; the incoming gradient goes to E5M2, trading mantissa for the range a
    gradient distribution needs.

    ``b`` is taken contraction-first, matching how a model already stores an
    expert weight. The kernel reads the other orientation, but the turn happens
    inside the quantizer on the fp8 payload rather than out here on the wider
    input, so handing this op a pre-transposed weight costs a full copy of it
    every step.

    Args:
        a: ``[total_M, K]`` bf16 or fp16, every expert's tokens stacked tight.
        b: ``[G, K, N]`` weights, same dtype as ``a``.
        group_offsets: ``[G + 1]`` ints, the first row of each expert in ``a``.
            The tight offsets, not a padded table -- the padded ones are the
            quantizer's business and never surface here. Rows from
            ``group_offsets[-1]`` on (a capacity-padded tail) come back as zeros,
            and so do their gradients.

    Returns:
        ``[total_M, N]``, in the dtype of ``a``.
    """
    return _forward(a, b, group_offsets)[0]


def _grouped_gemm_mxfp8_bwd(residuals, dout: jax.Array):
    a_col, a_col_scale, b_col, b_col_scale, group_offsets, total_m = residuals
    # dgrad contracts over N against the weight transpose, the same NT shape as
    # the forward. wgrad contracts over tokens, so it takes the colwise pair.
    grad_a, grad_b = _backward_from_quant(
        a_col, a_col_scale, b_col, b_col_scale, group_offsets, total_m, dout
    )
    return grad_a, grad_b, _empty_cotangent(group_offsets)


grouped_gemm_mxfp8.defvjp(_forward, _grouped_gemm_mxfp8_bwd)


def _gate_up_forward(a, w0, w1, group_offsets):
    """Quantize ``a`` once and contract it with both weights."""
    total_m = _check_operands(a, w0, group_offsets)
    _check_operands(a, w1, group_offsets)
    qa = quantize_mxfp8_grouped(a, group_offsets)
    out0, b0_col, b0_col_scale = _nt_with_quantized_a(qa, w0, group_offsets, a.dtype, total_m)
    out1, b1_col, b1_col_scale = _nt_with_quantized_a(qa, w1, group_offsets, a.dtype, total_m)
    residuals = (
        qa["col"],
        qa["col_scale"],
        b0_col,
        b0_col_scale,
        b1_col,
        b1_col_scale,
        group_offsets,
        total_m,
    )
    return (out0, out1), residuals


def _gate_up_bwd(residuals, dout):
    a_col, a_col_scale, b0_col, b0_col_scale, b1_col, b1_col_scale, group_offsets, total_m = residuals
    dout0, dout1 = dout
    grad_a0, grad_w0 = _backward_from_quant(
        a_col, a_col_scale, b0_col, b0_col_scale, group_offsets, total_m, dout0
    )
    grad_a1, grad_w1 = _backward_from_quant(
        a_col, a_col_scale, b1_col, b1_col_scale, group_offsets, total_m, dout1
    )
    return grad_a0 + grad_a1, grad_w0, grad_w1, _empty_cotangent(group_offsets)


@jax.custom_vjp
def grouped_gemm_mxfp8_gate_up(a, w0, w1, group_offsets):
    """Gate and up projections sharing one quantization of ``a``.

    ``grouped_gemm_mxfp8`` quantizes its activation itself, so calling it twice
    on the same tokens quantizes those tokens twice. The two weight tensors
    still quantize separately. The data gradients sum, which is what two
    separate calls add up to.
    """
    return _gate_up_forward(a, w0, w1, group_offsets)[0]


grouped_gemm_mxfp8_gate_up.defvjp(_gate_up_forward, _gate_up_bwd)


def pack_glu_columns(left: jax.Array, right: jax.Array) -> jax.Array:
    """Interleave 128-wide tiles so one GEMM tile holds a matching pair.

    ``left`` and ``right`` share every axis and end in ``I``. The result ends in
    ``2I``, laid out ``[left_0:128 | right_0:128 | left_128:256 | ...]``. This is
    the order the SiLU epilogue reads. Done once, when the weight is created.
    """
    if left.shape != right.shape:
        raise ValueError(f"pack_glu_columns: shapes differ, {left.shape} vs {right.shape}")
    i = left.shape[-1]
    if i % 128:
        raise ValueError(f"pack_glu_columns: last dim {i} must be a multiple of 128")
    tiles = i // 128
    lead = left.shape[:-1]
    left_t = left.reshape(*lead, tiles, 128)
    right_t = right.reshape(*lead, tiles, 128)
    return jnp.stack([left_t, right_t], axis=-2).reshape(*lead, 2 * i)


def unpack_glu_columns(paired: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Inverse of :func:`pack_glu_columns`."""
    n2 = paired.shape[-1]
    if n2 % 256:
        raise ValueError(f"unpack_glu_columns: last dim {n2} must be a multiple of 256")
    i = n2 // 2
    tiles = i // 128
    lead = paired.shape[:-1]
    tiled = paired.reshape(*lead, tiles, 2, 128)
    return tiled[..., 0, :].reshape(*lead, i), tiled[..., 1, :].reshape(*lead, i)


def _silu_up(gate: jax.Array, up: jax.Array, clamp_limit: float | None) -> jax.Array:
    """``silu(gate) * up`` in fp32, with DeepSeek's optional clamp, cast back."""
    g = gate.astype(jnp.float32)
    u = up.astype(jnp.float32)
    if clamp_limit is not None:
        g = jnp.clip(g, None, clamp_limit)
        u = jnp.clip(u, -clamp_limit, clamp_limit)
    return (jax.nn.silu(g) * u).astype(gate.dtype)


def _glu_gemm_forward(a, w_packed, group_offsets, clamp_limit):
    """One GEMM writes ``silu(gate) * up`` and keeps gate and up for the backward."""
    total_m = _check_operands(a, w_packed, group_offsets)
    if w_packed.shape[-1] % 256:
        raise ValueError(
            f"grouped_gemm_mxfp8_glu: packed N={w_packed.shape[-1]} must be a multiple of 256"
        )
    qa = quantize_mxfp8_grouped(a, group_offsets)
    # The weight is already [gate_128 | up_128 | ...]. Quantize that buffer.
    b_row, b_row_scale, b_col, b_col_scale = quantize_mxfp8_weights(w_packed, jnp.float8_e4m3fn)
    out, gate, up = grouped_gemm_mxfp8_nt_glu(
        qa["row"],
        qa["row_scale"],
        b_row,
        b_row_scale,
        qa["row_offsets"],
        group_offsets_out=group_offsets,
        out_dtype=a.dtype,
        clamp_limit=clamp_limit,
    )
    out = out[:total_m]
    # Unclamped GEMM results. The SiLU derivative reads these, so the backward
    # does not replay the contraction.
    gate = gate[:total_m]
    up = up[:total_m]
    residuals = (
        gate,
        up,
        qa["col"],
        qa["col_scale"],
        b_col,
        b_col_scale,
        group_offsets,
        total_m,
    )
    return out, residuals


def _glu_gemm_bwd(clamp_limit, residuals, grad_h):
    (
        gate,
        up,
        a_col,
        a_col_scale,
        b_col,
        b_col_scale,
        group_offsets,
        total_m,
    ) = residuals
    _, vjp = jax.vjp(lambda g, u: _silu_up(g, u, clamp_limit), gate, up)
    grad_gate, grad_up = vjp(grad_h)
    dpre = pack_glu_columns(grad_gate, grad_up)
    qd = quantize_mxfp8_grouped(dpre, group_offsets, out_dtype=jnp.float8_e5m2)
    grad_a = grouped_gemm_mxfp8_nt(
        qd["row"],
        qd["row_scale"],
        b_col,
        b_col_scale,
        qd["row_offsets"],
        group_offsets_out=group_offsets,
        out_dtype=grad_h.dtype,
    )[:total_m]
    grad_w = grouped_gemm_mxfp8_wgrad(
        a_col,
        a_col_scale,
        qd["col"],
        qd["col_scale"],
        qd["col_offsets"],
        out_dtype=grad_h.dtype,
    )
    return grad_a, grad_w, _empty_cotangent(group_offsets)


@functools.partial(jax.custom_vjp, nondiff_argnums=(3,))
def grouped_gemm_mxfp8_glu(
    a: jax.Array,
    w_packed: jax.Array,
    group_offsets: jax.Array,
    clamp_limit: float | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``silu(gate) * up`` in one MXFP8 GEMM.

    ``w_packed`` is ``[G, K, 2I]`` already in tile order (see
    :func:`pack_glu_columns`). The forward quantizes that buffer and does not
    permute it. Gate and up are saved from the epilogue, and the weight
    gradient comes back in the packed order.
    """
    return _glu_gemm_forward(a, w_packed, group_offsets, clamp_limit)[0]


grouped_gemm_mxfp8_glu.defvjp(_glu_gemm_forward, _glu_gemm_bwd)
