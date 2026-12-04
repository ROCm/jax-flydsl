# SPDX-License-Identifier: Apache-2.0
"""Grouped MXFP8 quantization: both operand orientations in one pass.

MXFP8 gives every aligned block of 32 elements along the reduction axis its own
E8M0 (exponent-only) scale, so an outlier costs precision only within its own
block instead of across the whole tensor. The cost is 1 byte per 32 elements,
about 3% on top of the fp8 payload.

A training step needs the *same* tensor blocked along two different axes. The
forward contracts over columns, so blocks run along rows; the weight gradient
contracts over rows, so blocks run along columns, and a block of one is not
derivable from the blocks of the other. This kernel emits both from a single
read: one coalesced tile load feeds two halves, one casting rowwise and one
casting the transpose while staging it through LDS to keep the write coalesced.
Quantizing twice instead would cost a second pass over the largest intermediate
in the block.

Padding is where this gets fiddly. Each expert's rows are padded up to a tile
boundary independently, and the two orientations use different boundaries -- 64
rows for the row layout, 128 for the column layout -- so they disagree on where
every group after the first begins. The kernel therefore returns its own lens
and offsets per orientation, computed on device, and those are what the GEMMs
must be given. Do not reuse the input offsets.
"""

import jax
import jax.numpy as jnp

from jax_flydsl import flydsl_call
from jax_flydsl.ops._ragged import as_i64_bytes, checked_offsets, from_i64_bytes, i64_bytes_len
from jax_flydsl.device_utils import require_gfx950

# Block length of one E8M0 scale, fixed by the MX format.
SCALE_BLOCK = 32

# Per-group padding granularity, one per orientation. Set by the kernel's tile
# shape, and the reason the two orientations need separate offset tables.
ROW_PAD = 64
COL_PAD = 128


def _ceil(n: int, mult: int) -> int:
    return -(-n // mult) * mult


def row_padded_rows(total_m: int, g: int) -> int:
    """Rows in the rowwise output: every group padded up to ``ROW_PAD``."""
    return _ceil(total_m + g * ROW_PAD, ROW_PAD)


def col_padded_rows(total_m: int, g: int) -> int:
    """Columns in the colwise output: every group padded up to ``COL_PAD``."""
    return _ceil(total_m + g * COL_PAD, COL_PAD)


def _scale_i32_len(free: int, contract: int) -> int:
    """int32 words holding an E8M0 scale of logical shape ``[free, contract//32]``.

    One byte per block, row-major, rounded up to a whole dword.
    """
    return -(-(free * (contract // SCALE_BLOCK)) // 4)


def scale_bytes(packed: jax.Array, free: int, contract: int) -> jax.Array:
    """Reinterpret a packed E8M0 buffer as ``[free, contract//32]`` raw bytes.

    The kernel writes E8M0 as dword-packed bytes. Kept packed on the way to the
    GEMM, which wants exactly these bytes; unpack only to inspect a scale, as
    :func:`dequantize_mxfp8` does.
    """
    flat = jax.lax.bitcast_convert_type(packed, jnp.uint8).reshape(-1)
    return flat[: free * (contract // SCALE_BLOCK)].reshape(free, contract // SCALE_BLOCK)


def dequantize_mxfp8(q: jax.Array, packed_scale: jax.Array) -> jax.Array:
    """Undo the quantization of ``q[free, contract]`` to float32, for checking.

    E8M0 is a bare exponent with a bias of 127, so a scale is ``2**(byte - 127)``
    and 0xFF is NaN.
    """
    free, contract = q.shape
    e8m0 = scale_bytes(packed_scale, free, contract).astype(jnp.int32)
    scale = jnp.exp2((e8m0 - 127).astype(jnp.float32))
    blocks = q.astype(jnp.float32).reshape(free, contract // SCALE_BLOCK, SCALE_BLOCK)
    return (blocks * scale[:, :, None]).reshape(free, contract)


_FP8_MAX = {jnp.dtype(jnp.float8_e4m3fn): 448.0, jnp.dtype(jnp.float8_e5m2): 57344.0}


def _e8m0_exponent(amax: jax.Array, out_dtype) -> jax.Array:
    """The E8M0 exponent for each block: the smallest one that fits its peak.

    Takes ``amax`` in whatever precision it was reduced in -- only its exponent
    survives, so reducing in bf16 loses nothing and saves reading a widened copy
    of the input.
    """
    exp = jnp.ceil(jnp.log2(amax.astype(jnp.float32) / _FP8_MAX[jnp.dtype(out_dtype)]))
    return jnp.clip(jnp.where(amax > 0, exp, 0.0), -127.0, 127.0)


def _pack_e8m0(exp: jax.Array) -> jax.Array:
    """Bias and pack an exponent array into the dword-packed bytes kernels read."""
    return jax.lax.bitcast_convert_type(
        (exp + 127).astype(jnp.uint8).reshape(-1, 4), jnp.int32
    )


def quantize_mxfp8(x: jax.Array, out_dtype=jnp.float8_e4m3fn):
    """Quantize ``x[free, contract]`` to MXFP8 along its last axis, in JAX.

    There is no dense MXFP8 quantize kernel here yet. Only weights come through here: they are quantized once per
    step and are small beside the activations, which take the fused kernel path
    in :func:`quantize_mxfp8_grouped`. Ragged groups are not handled -- there is
    no padding and no offset table, because a weight tensor has neither.

    Returns the fp8 payload and its dword-packed E8M0 scale, in the layout the
    GEMMs read and :func:`dequantize_mxfp8` inverts.
    """
    if x.ndim != 2:
        raise ValueError(f"quantize_mxfp8: x must be 2D [free, contract], got {x.shape}")
    if jnp.dtype(out_dtype) not in _FP8_MAX:
        raise ValueError(f"quantize_mxfp8: out_dtype must be an fp8 dtype, got {out_dtype}")

    free, contract = x.shape
    if contract % SCALE_BLOCK:
        raise ValueError(
            f"quantize_mxfp8: contract={contract} must be a multiple of {SCALE_BLOCK}"
        )
    if (free * (contract // SCALE_BLOCK)) % 4:
        raise ValueError(
            f"quantize_mxfp8: {free}x{contract // SCALE_BLOCK} scale bytes do not "
            f"fill whole int32 words"
        )

    blocks = x.reshape(free, contract // SCALE_BLOCK, SCALE_BLOCK)
    exp = _e8m0_exponent(jnp.max(jnp.abs(blocks), axis=-1), out_dtype)
    q = (blocks.astype(jnp.float32) / jnp.exp2(exp)[:, :, None]).astype(out_dtype)
    return q.reshape(free, contract), _pack_e8m0(exp)


def _mark_for_checkpoint(arrays):
    """Name the quantized weights so a remat policy can choose to keep them.

    Under ``remat_policy: full`` the backward replays the forward, and these get
    recomputed -- 4.3 GB re-read per weight at DeepSeek shapes, which the profile
    puts at 35-40% of all GPU time. That trade only makes sense for activations:
    a quantized weight pair is *half* the size of the bf16 weight it came from,
    which is already resident, so recomputing it saves no memory at all.

    ``checkpoint_name`` is inert unless a policy asks for the name. MaxText's
    ``minimal_with_quantization`` asks for exactly "quantization" (see
    ``layers/decoders.py`` minimal_policy), and nothing in either tree was
    tagging it, so the policy had nothing to save.
    """
    from jax.ad_checkpoint import checkpoint_name

    return tuple(checkpoint_name(a, "quantization") for a in arrays)


def quantize_mxfp8_weights(w: jax.Array, out_dtype=jnp.float8_e4m3fn):
    """Both orientations of ``w[G, K, N]`` weights, blocked along K and along N.

    The forward contracts over K and the data gradient over N, and a block of
    one blocking is not derivable from the blocks of the other, so a training
    step wants both. Neither is padded or grouped: a weight tensor is dense.

    ``w`` arrives contraction-first, which is how a caller already holds its
    weights, so the colwise half needs no rearrangement at all. The rowwise half
    is the one that has to be turned, and it follows the rule the colwise half
    used to: reduce in ``w``'s own layout so both reads stay on ``w``, and leave
    only the fp8 payload to be transposed, which is half the bytes of turning
    the input, and the scale array a further thirty-second of that.

    Returns ``(row, row_scale, col, col_scale)``: ``[G, N, K]`` blocked along K,
    then ``[G, K, N]`` blocked along N, each with its dword-packed E8M0.
    """
    if w.ndim != 3:
        raise ValueError(f"quantize_mxfp8_weights: w must be 3D [G, K, N], got {w.shape}")
    if jnp.dtype(out_dtype) not in _FP8_MAX:
        raise ValueError(f"quantize_mxfp8_weights: out_dtype must be an fp8 dtype, got {out_dtype}")

    g, k, n = w.shape
    if k % SCALE_BLOCK:
        raise ValueError(f"quantize_mxfp8_weights: K={k} must be a multiple of {SCALE_BLOCK}")
    if (g * n * (k // SCALE_BLOCK)) % 4:
        raise ValueError(
            "quantize_mxfp8_weights: the rowwise scale does not fill whole int32 words: "
            f"G*N*(K//{SCALE_BLOCK}) = {g}*{n}*{k // SCALE_BLOCK} = "
            f"{g * n * (k // SCALE_BLOCK)} is not a multiple of 4"
        )

    col, col_scale = quantize_mxfp8(w.reshape(g * k, n), out_dtype)

    blocks = w.reshape(g, k // SCALE_BLOCK, SCALE_BLOCK, n)
    exp = _e8m0_exponent(jnp.max(jnp.abs(blocks), axis=2), out_dtype)
    row = (blocks.astype(jnp.float32) / jnp.exp2(exp)[:, :, None, :]).astype(out_dtype)
    row = jnp.swapaxes(row.reshape(g, k, n), 1, 2)
    row_scale = _pack_e8m0(jnp.swapaxes(exp, 1, 2))
    return _mark_for_checkpoint((row, row_scale, col.reshape(g, k, n), col_scale))


def quantize_mxfp8_grouped(
    x: jax.Array,
    group_offsets: jax.Array,
    *,
    out_dtype=jnp.float8_e4m3fn,
):
    """Quantize ``x[total_M, N]`` to MXFP8 in both orientations at once.

    Args:
        x: ``[total_M, N]`` bf16 or fp16, every expert's tokens stacked.
        group_offsets: ``[G + 1]`` ints, the first row of each expert.
        out_dtype: ``jnp.float8_e4m3fn`` for activations and weights, or
            ``jnp.float8_e5m2`` for gradients, which need range over precision.

    Returns:
        A dict with the rowwise operand (``row``, ``row_scale``, ``row_sizes``,
        ``row_offsets``) blocked along N, and the colwise operand (``col``,
        ``col_scale``, ``col_sizes``, ``col_offsets``) which is transposed to
        ``[N, M_pad_col]`` and blocked along M. Scales stay dword-packed; use
        :func:`scale_bytes` or :func:`dequantize_mxfp8` to read them. The sizes and
        offsets describe the *padded* layout and differ between the two.
    """
    from jax_flydsl.kernels.quantize.quantize_mxfp8 import compile_grouped_qdual, in_elt
    require_gfx950("quantize_mxfp8_grouped")

    if x.ndim != 2:
        raise ValueError(f"quantize_mxfp8_grouped: x must be 2D [total_M, N], got {x.shape}")
    if x.dtype not in (jnp.bfloat16, jnp.float16):
        raise ValueError(f"quantize_mxfp8_grouped: x must be bf16 or fp16, got {x.dtype}")
    if out_dtype not in (jnp.float8_e4m3fn, jnp.float8_e5m2):
        raise ValueError(f"quantize_mxfp8_grouped: out_dtype must be an fp8 dtype, got {out_dtype}")
    group_offsets = checked_offsets("quantize_mxfp8_grouped", group_offsets, None, x.shape[0])

    total_m, n = x.shape
    g = group_offsets.shape[0] - 1
    if n % SCALE_BLOCK != 0:
        raise ValueError(f"quantize_mxfp8_grouped: N={n} must be a multiple of {SCALE_BLOCK}")

    n_pad = _ceil(n, COL_PAD)
    m_pad_row = row_padded_rows(total_m, g)
    m_pad_col = col_padded_rows(total_m, g)

    launcher = compile_grouped_qdual(
        total_m,
        n,
        g,
        m_pad_row,
        m_pad_col,
        elt=in_elt(x.dtype),
        out_fp8="e5m2" if out_dtype == jnp.float8_e5m2 else "e4m3",
    )

    # Buffer order is X, Qr, ASp, AtQd, AtSp, GO, GR, GC, LR, LC: one real input
    # plus the offsets, and eight outputs. The kernel fills the padded lens and
    # offsets itself, so no group metadata is computed host-side.
    outs = flydsl_call(
        x.reshape(-1),
        as_i64_bytes(group_offsets),
        kernel=launcher,
        out_shape=[
            jax.ShapeDtypeStruct((m_pad_row * n_pad,), out_dtype),
            jax.ShapeDtypeStruct((_scale_i32_len(m_pad_row, n_pad),), jnp.int32),
            jax.ShapeDtypeStruct((n * m_pad_col,), out_dtype),
            jax.ShapeDtypeStruct((_scale_i32_len(n, m_pad_col),), jnp.int32),
            jax.ShapeDtypeStruct((i64_bytes_len(g + 1),), jnp.int32),
            jax.ShapeDtypeStruct((i64_bytes_len(g + 1),), jnp.int32),
            jax.ShapeDtypeStruct((i64_bytes_len(g),), jnp.int32),
            jax.ShapeDtypeStruct((i64_bytes_len(g),), jnp.int32),
        ],
        output_positions=[1, 2, 3, 4, 6, 7, 8, 9],
    )
    row, row_scale, col, col_scale, offs_row, offs_col, lens_row, lens_col = outs

    return {
        "row": row.reshape(m_pad_row, n_pad),
        "row_scale": row_scale,
        "row_sizes": from_i64_bytes(lens_row),
        "row_offsets": from_i64_bytes(offs_row),
        "col": col.reshape(n, m_pad_col),
        "col_scale": col_scale,
        "col_sizes": from_i64_bytes(lens_col),
        "col_offsets": from_i64_bytes(offs_col),
    }
