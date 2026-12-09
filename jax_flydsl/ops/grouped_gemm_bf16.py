# SPDX-License-Identifier: Apache-2.0
"""Grouped bf16 GEMM for MoE: forward, data gradient and weight gradient.

Every expert's tokens are stacked in one ``[total_M, K]`` buffer and
``group_offsets[g]`` is the first row of expert ``g``. Shapes are static; only the
contents of ``group_offsets`` vary, and the kernels read them on the device, so a
step never syncs token counts back to the host.

The three GEMMs of a training step, with ``b`` laid out ``[G, K, N]`` as in
``jax.lax.ragged_dot``, and the kernel that runs each:

    forward  out[rows_g] = a[rows_g] @ b[g]          grouped_gemm_bf16_nn
    dgrad    da[rows_g]  = dout[rows_g] @ b[g].T     grouped_gemm_bf16_nt
    wgrad    db[g]       = a[rows_g].T @ dout[rows_g] grouped_gemm_bf16_wgrad

``grouped_gemm_bf16`` binds them with a ``custom_vjp``; it is the op a model calls.
Rows outside ``[group_offsets[0], group_offsets[-1])`` come back as zeros. The nn and nt
ops can skip that zeroing pass (``zero_outside_groups=False``) for a caller that masks
those rows itself or never reads them.

``grouped_gemm_bf16_nn(..., row_index=)`` and ``grouped_gemm_bf16_wgrad(..., a_row_index=)`` gather the A
rows inside the kernel, so an MoE dispatch does not materialize the gathered copy. They are forward and
weight-gradient building blocks with no VJP of their own.
"""

import jax
import jax.numpy as jnp
import numpy as np

from jax_flydsl import flydsl_call
from jax_flydsl.ops._ragged import as_i64_bytes, checked_offsets, zero_outside
from jax_flydsl.device_utils import require_gfx950

BLOCK_M = 256
BLOCK_N = 256
# K depth of one LDS tile; the NT and NN contractions must be a multiple of it.
BLOCK_K = 64


def _check_bf16(name: str, *xs: jax.Array) -> None:
    for x in xs:
        if x.dtype != jnp.bfloat16:
            raise ValueError(f"{name}: only bfloat16 supported, got {x.dtype}")




def _m_tile_table(group_offsets: jax.Array, upper: int, _method: str = "compare_all") -> jax.Array:
    """(expert, first row, row count) per M tile, flattened; one expert per tile.

    Cut on the device from the offsets, so building it costs no host sync. Tiles past
    the last live one get zero rows and do nothing. ``group_offsets`` must be
    non-decreasing, as ``checked_offsets`` makes them; ``_method`` is for tests.
    """
    offs = group_offsets.astype(jnp.int32)
    lens = offs[1:] - offs[:-1]
    blocks = (lens + BLOCK_M - 1) // BLOCK_M
    first = jnp.cumsum(blocks) - blocks
    idx = jnp.arange(upper, dtype=jnp.int32)
    # side="right" skips empty experts, whose first tile index equals the next expert's.
    # compare_all is one [upper, G] compare and a sum (17k int32 at 544 tiles, G=32). The default
    # method is a while loop, which XLA does not fuse, so it stays a separate loop on every
    # call; inside a lax.scan over layers, that is once per layer.
    g = jnp.clip(jnp.searchsorted(first, idx, side="right", method=_method) - 1, 0, lens.shape[0] - 1)
    local = idx - first[g]
    live = idx < first[-1] + blocks[-1]
    rows = jnp.where(live, jnp.clip(lens[g] - local * BLOCK_M, 0, BLOCK_M), 0)
    start = jnp.where(live, offs[g] + local * BLOCK_M, 0)
    return jnp.stack([g, start, rows], axis=1).astype(jnp.int32).reshape(-1)


def _grouped_rows(compile_fn, a, b, group_offsets, n, k, group_m, zero_outside_groups, row_index=None):
    from jax_flydsl.kernels.grouped_gemm.grouped_gemm_bf16 import m_tile_upper_bound

    total_m = a.shape[0] if row_index is None else row_index.shape[0]
    g = b.shape[0]
    upper = m_tile_upper_bound(total_m, BLOCK_M, g)
    gather = {} if row_index is None else {"gather_rows": a.shape[0], "total_m": total_m}
    launcher = compile_fn(upper, n, k, g, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, GROUP_M=group_m, xcd_band=32, **gather)
    extra = () if row_index is None else (row_index,)
    out = flydsl_call(
        a.reshape(-1),
        b.reshape(-1),
        _m_tile_table(group_offsets, upper),
        *extra,
        kernel=launcher,
        out_shape=jax.ShapeDtypeStruct((total_m * n,), jnp.bfloat16),
        scalars={"c_n": n},
        output_positions=[2],
    )
    out = out.reshape(total_m, n)
    # The kernels write only the rows inside the groups; the rest of the buffer is uninitialized.
    return zero_outside(out, group_offsets) if zero_outside_groups else out


def _row_index_i32(name: str, row_index: jax.Array, a: jax.Array) -> jax.Array:
    """Validate a gather index for the ``[R, K]`` source ``a`` and return it as int32.

    The kernel reads zeros for an index outside ``[0, R)``. Indices are mapped to ``R`` before the int32
    cast, so a wide integer such as ``2**32 + 5`` reads zeros instead of wrapping to row 5.
    """
    from jax_flydsl.kernels.grouped_gemm.grouped_gemm_bf16 import check_gather_extent

    if row_index.ndim != 1 or not jnp.issubdtype(row_index.dtype, jnp.integer):
        raise ValueError(f"{name}: row_index must be a 1-D integer array, got {row_index.shape} {row_index.dtype}")
    if a.ndim != 2:
        raise ValueError(f"{name}: the gather source must be 2D, got {a.shape}")
    n_src = a.shape[0]
    check_gather_extent(n_src, a.shape[1])
    ok = (row_index >= 0) & (row_index < n_src)
    return jnp.where(ok, row_index, n_src).astype(jnp.int32)


def grouped_gemm_bf16_nt(
    a: jax.Array, b: jax.Array, group_offsets: jax.Array, *, zero_outside_groups: bool = True
) -> jax.Array:
    """Per-expert ``out[rows_g] = a[rows_g] @ b[g].T`` -- the data gradient.

    Args:
        a: ``[total_M, K]`` bf16, every expert's rows stacked.
        b: ``[G, N, K]`` bf16, read in place (no transposed copy).
        group_offsets: ``[G + 1]`` ints, the first row of each expert in ``a``.
        zero_outside_groups: zero the rows outside ``[group_offsets[0], group_offsets[-1])``
            (default). With False they are left unwritten and hold arbitrary data, NaN and Inf
            included, which saves a pass over the whole ``[total_M, N]`` output. Mask them with
            ``jnp.where``, not by multiplying by zero (``0 * NaN`` is NaN). Offsets are clamped
            either way, so this never reads or writes out of bounds.

    Returns:
        ``[total_M, N]`` bf16, zero outside the groups unless ``zero_outside_groups=False``.
    """
    from jax_flydsl.kernels.grouped_gemm.grouped_gemm_bf16 import _compile_grouped_bf16_nt
    require_gfx950("grouped_gemm_bf16_nt")

    name = "grouped_gemm_bf16_nt"
    _check_bf16(name, a, b)
    if a.ndim != 2 or b.ndim != 3 or b.shape[2] != a.shape[1]:
        raise ValueError(f"{name}: need a [M, K] and b [G, N, K], got {a.shape} and {b.shape}")
    group_offsets = checked_offsets(name, group_offsets, b.shape[0], a.shape[0])
    k, n = a.shape[1], b.shape[1]
    if k % BLOCK_K or k < 2 * BLOCK_K:
        raise ValueError(f"{name}: K={k} must be a multiple of {BLOCK_K} and at least {2 * BLOCK_K}")
    return _grouped_rows(_compile_grouped_bf16_nt, a, b, group_offsets, n, k, 4, zero_outside_groups)


def grouped_gemm_bf16_nn(
    a: jax.Array,
    b: jax.Array,
    group_offsets: jax.Array,
    *,
    zero_outside_groups: bool = True,
    row_index: jax.Array | None = None,
) -> jax.Array:
    """Per-expert ``out[rows_g] = a[rows_g] @ b[g]`` -- the forward.

    Args:
        a: ``[total_M, K]`` bf16, every expert's tokens stacked; with ``row_index``, the ``[R, K]`` gather source.
        b: ``[G, K, N]`` bf16 expert weights.
        group_offsets: ``[G + 1]`` ints, the first row of each expert in the (gathered) operand.
        zero_outside_groups: zero the rows outside ``[group_offsets[0], group_offsets[-1])``
            (default). With False they are left unwritten and hold arbitrary data, NaN and Inf
            included, which saves a pass over the whole ``[total_M, N]`` output. Mask them with
            ``jnp.where``, not by multiplying by zero (``0 * NaN`` is NaN). Offsets are clamped
            either way, so this never reads or writes out of bounds.
        row_index: optional ``[total_M]`` ints. Row ``r`` of the operand is then ``a[row_index[r]]``, read by
            the kernel's A loads with no gathered copy; an index outside ``[0, R)`` reads zeros. Bitwise equal to
            gathering first. Not differentiable: :func:`grouped_gemm_bf16` has no ``row_index``.

    Returns:
        ``[total_M, N]`` bf16, zero outside the groups unless ``zero_outside_groups=False``.
    """
    from jax_flydsl.kernels.grouped_gemm.grouped_gemm_bf16 import _compile_grouped_bf16_nn
    require_gfx950("grouped_gemm_bf16_nn")

    name = "grouped_gemm_bf16_nn"
    _check_bf16(name, a, b)
    if a.ndim != 2 or b.ndim != 3 or b.shape[1] != a.shape[1]:
        raise ValueError(f"{name}: need a [M, K] and b [G, K, N], got {a.shape} and {b.shape}")
    if row_index is not None:
        row_index = _row_index_i32(name, row_index, a)
    total_m = a.shape[0] if row_index is None else row_index.shape[0]
    group_offsets = checked_offsets(name, group_offsets, b.shape[0], total_m)
    k, n = a.shape[1], b.shape[2]
    if k % BLOCK_K or k < 2 * BLOCK_K:
        raise ValueError(f"{name}: K={k} must be a multiple of {BLOCK_K} and at least {2 * BLOCK_K}")
    # Upstream's heuristic: a taller super-tile once one expert's weight slab passes 24 MiB.
    group_m = 8 if k * n * 2 > 24 << 20 else 4
    return _grouped_rows(_compile_grouped_bf16_nn, a, b, group_offsets, n, k, group_m, zero_outside_groups, row_index)


def grouped_gemm_bf16_wgrad(
    a: jax.Array,
    b: jax.Array,
    group_offsets: jax.Array,
    group_sizes: jax.Array | None = None,
    *,
    trans_c: bool = False,
    a_row_index: jax.Array | None = None,
) -> jax.Array:
    """Per-expert ``out[g] = a[rows_g].T @ b[rows_g]`` -- the weight gradient.

    Args:
        a: ``[total_M, OUT_M]`` bf16; with ``a_row_index``, the ``[R, OUT_M]`` gather source.
        b: ``[total_M, OUT_N]`` bf16, matching rows.
        group_offsets: ``[G + 1]`` ints, the first row of each expert.
        group_sizes: ``[G]`` ints, valid rows per expert. Defaults to the spans
            between offsets; pass it when each expert's span is padded, and the
            padding tail is not read.
        trans_c: emit ``[G, OUT_N, OUT_M]`` instead of ``[G, OUT_M, OUT_N]``.
        a_row_index: optional ``[total_M]`` ints. Row ``r`` of the A operand is then ``a[a_row_index[r]]``,
            read by the kernel with no gathered copy; an index outside ``[0, R)`` reads zeros. Bitwise equal to
            gathering first.

    Returns:
        ``[G, OUT_M, OUT_N]`` bf16, or transposed if ``trans_c``.
    """
    from jax_flydsl.kernels.grouped_gemm.grouped_gemm_bf16 import _compile_grouped_bf16_wgrad
    require_gfx950("grouped_gemm_bf16_wgrad")

    name = "grouped_gemm_bf16_wgrad"
    _check_bf16(name, a, b)
    if a_row_index is not None:
        a_row_index = _row_index_i32(name, a_row_index, a)
    a_rows = a.shape[0] if a_row_index is None else a_row_index.shape[0]
    if a.ndim != 2 or b.ndim != 2 or a_rows != b.shape[0]:
        raise ValueError(f"{name}: a and b must be 2D and share the row dim, got {a.shape} and {b.shape}")
    g = group_offsets.shape[0] - 1 if group_sizes is None else group_sizes.shape[0]
    group_offsets = checked_offsets(name, group_offsets, g, a_rows)
    spans = group_offsets[1:] - group_offsets[:-1]
    group_sizes = spans if group_sizes is None else jnp.clip(group_sizes.astype(jnp.int32), 0, spans)

    out_m, out_n = a.shape[1], b.shape[1]
    gather = {} if a_row_index is None else {"gather_rows": a.shape[0], "total_m": a_rows}
    launcher = _compile_grouped_bf16_wgrad(
        out_m, out_n, g, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, trans_c=trans_c, group_m=4, xcd_band=32, **gather
    )
    extra = () if a_row_index is None else (a_row_index,)
    out = flydsl_call(
        a.reshape(-1),
        b.reshape(-1),
        as_i64_bytes(group_offsets),
        as_i64_bytes(group_sizes),
        *extra,
        kernel=launcher,
        out_shape=jax.ShapeDtypeStruct((g * out_m * out_n,), jnp.bfloat16),
        scalars={"out_m_rt": out_m, "out_n_rt": out_n},
        output_positions=[2],
    )
    return out.reshape((g, out_n, out_m) if trans_c else (g, out_m, out_n))


@jax.custom_vjp
def grouped_gemm_bf16(a: jax.Array, b: jax.Array, group_offsets: jax.Array) -> jax.Array:
    """Differentiable per-expert ``out[rows_g] = a[rows_g] @ b[g]``, like ``jax.lax.ragged_dot``.

    Args:
        a: ``[total_M, K]`` bf16, every expert's tokens stacked.
        b: ``[G, K, N]`` bf16 expert weights.
        group_offsets: ``[G + 1]`` ints, the first row of each expert:
            ``[0, *cumsum(group_sizes)]``. Rows from ``group_offsets[-1]`` on are zero.

    Returns:
        ``[total_M, N]`` bf16. K and N must both be multiples of 64 and at least
        128: K is the forward's contraction and N the data gradient's.
    """
    return grouped_gemm_bf16_nn(a, b, group_offsets)


def _fwd(a, b, group_offsets):
    return grouped_gemm_bf16_nn(a, b, group_offsets), (a, b, group_offsets)


def _bwd(residuals, dout):
    a, b, group_offsets = residuals
    # b is [G, K, N]: the NT kernel reads it as [G, N', K'] with N'=K, K'=N.
    da = grouped_gemm_bf16_nt(dout, b, group_offsets)
    db = grouped_gemm_bf16_wgrad(a, dout, group_offsets)
    return da, db, np.zeros(group_offsets.shape, jax.dtypes.float0)


grouped_gemm_bf16.defvjp(_fwd, _bwd)
