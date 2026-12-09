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

``grouped_gemm_bf16_wgrad_accum`` runs the weight gradient with a store that adds it into one layer of a stacked
float32 accumulator, for gradient accumulation across layers or microbatches without a bf16 gradient in between.

``grouped_gemm_bf16_nn_scatter`` and ``grouped_gemm_bf16_nt_scatter`` also write chosen rows of the output, scaled,
to rows of a second buffer (an MoE combine or dispatch backward for tokens with one kept slot). Not differentiable.
"""

import operator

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


def _layer_i32(name: str, layer, num_layers: int) -> jax.Array:
    """``layer`` as an int32[1], clamped to ``[0, num_layers)`` before the cast so no integer dtype can wrap."""
    if isinstance(layer, (bool, np.bool_)):
        raise ValueError(f"{name}: layer must be an integer scalar, got {layer!r}")
    if isinstance(layer, (int, np.integer)):
        return jnp.full((1,), min(max(int(layer), 0), num_layers - 1), jnp.int32)
    layer = jnp.asarray(layer)
    if layer.ndim != 0 or not jnp.issubdtype(layer.dtype, jnp.integer):
        raise ValueError(f"{name}: layer must be an integer scalar, got {layer.shape} {layer.dtype}")
    # Cap the bound at the dtype's own range: a bound past it would wrap in a narrow dtype (uint8 299 -> 43).
    hi = min(num_layers - 1, int(jnp.iinfo(layer.dtype).max))
    return jnp.clip(layer, 0, hi).astype(jnp.int32).reshape(1)


def grouped_gemm_bf16_wgrad_accum(
    a: jax.Array,
    b: jax.Array,
    group_offsets: jax.Array,
    acc: jax.Array | tuple[jax.Array, jax.Array],
    layer: jax.Array | int,
    *,
    round_bf16: bool,
    mode: str = "accum",
    group_sizes: jax.Array | None = None,
    a_row_index: jax.Array | None = None,
):
    """:func:`grouped_gemm_bf16_wgrad` accumulated into one layer of a stacked float32 accumulator.

    The weight gradient ``dw[g] = a[rows_g].T @ b[rows_g]`` goes into layer ``layer`` of ``acc``: a float32
    ``[L, G, OUT_M, OUT_N]`` array, or a tuple of two ``[L, G, OUT_M, OUT_N / 2]`` arrays holding the left and right
    column halves (``OUT_N / 2`` a multiple of 256), e.g. the gradients of two weights whose concatenation the forward
    multiplied by. ``mode``:

    * ``"init"``: ``acc[layer] = r(dw)``; returns ``acc`` with that layer replaced (same structure).
    * ``"accum"``: ``acc[layer] += r(dw)``; returns ``acc`` with that layer updated.
    * ``"final"``: returns ``bf16(acc[layer] + r(dw))``, ``[G, OUT_M, OUT_N]``; ``acc`` is only read.

    ``r`` is the identity with ``round_bf16=False`` (the float32 sum is added unrounded), and rounds to bf16 and back
    with ``round_bf16=True``, which makes every mode bit-identical to :func:`grouped_gemm_bf16_wgrad` followed by the
    same float32 arithmetic in XLA. It has no default: the two differ in the low bits of every element.

    In "init" and "accum" the kernel updates ``acc`` in place through an input/output alias. Donate ``acc`` to the
    enclosing ``jax.jit`` or carry it through a ``lax.scan``; otherwise XLA first copies the whole accumulator so the
    caller's array stays unchanged. ``layer`` is an integer scalar, clamped to ``[0, L)`` like the start index of
    ``lax.dynamic_update_slice`` (``-1`` is layer 0); it may be traced. The other arguments are as for
    :func:`grouped_gemm_bf16_wgrad` (untransposed output only), ``a_row_index`` included. Not differentiable, and
    under ``jax.vmap`` each batch element updates its own copy of ``acc``.
    """
    from jax_flydsl.kernels.grouped_gemm.grouped_gemm_bf16 import ACC_MODES, _compile_grouped_bf16_wgrad_accum
    require_gfx950("grouped_gemm_bf16_wgrad_accum")

    name = "grouped_gemm_bf16_wgrad_accum"
    if mode not in ACC_MODES:
        raise ValueError(f"{name}: mode must be one of {ACC_MODES}, got {mode!r}")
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

    parts = tuple(acc) if isinstance(acc, (tuple, list)) else (acc,)
    out_m, out_n = a.shape[1], b.shape[1]
    n_parts = len(parts)
    if n_parts not in (1, 2) or out_n % n_parts:
        raise ValueError(f"{name}: acc must be one array or two column halves, got {n_parts} for OUT_N={out_n}")
    pw = out_n // n_parts
    if n_parts > 1 and pw % BLOCK_N:
        raise ValueError(f"{name}: a column half of {pw} must be a multiple of {BLOCK_N}")
    num_layers = parts[0].shape[0] if parts[0].ndim == 4 else 0
    for p in parts:
        if p.dtype != jnp.float32 or p.shape != (num_layers, g, out_m, pw) or num_layers < 1:
            raise ValueError(f"{name}: acc parts must be float32 (L >= 1, {g}, {out_m}, {pw}), got {p.dtype} {p.shape}")
    layer_arr = _layer_i32(name, layer, num_layers)

    gather = {} if a_row_index is None else {"gather_rows": a.shape[0], "total_m": a_rows}
    launcher = _compile_grouped_bf16_wgrad_accum(
        out_m, out_n, g, num_layers, n_parts=n_parts, mode=mode, round_bf16=bool(round_bf16),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, group_m=4, xcd_band=32, **gather,
    )
    flat = [p.reshape(-1) for p in parts]
    acc1 = flat[1] if n_parts == 2 else jnp.zeros((1,), jnp.float32)
    args = (a.reshape(-1), b.reshape(-1), flat[0], acc1, as_i64_bytes(group_offsets), as_i64_bytes(group_sizes),
            layer_arr)
    if a_row_index is not None:
        args += (a_row_index,)
    scalars = {"out_m_rt": out_m, "out_n_rt": out_n}
    # Launcher buffer slots: A 0, B 1, ACC0 2, ACC1 3, D 4, offsets 5, sizes 6, layer 7, [row_index 8]. The bridge
    # gives an output (aliased or not) no input slot, and lists outputs in slot order. "final" writes only D. The
    # other modes alias each accumulator part to the output at its own slot; D (unwritten) is the last output, a
    # one-element placeholder. With one part, ACC1 is a one-element input the kernel never reads.
    if mode == "final":
        out = flydsl_call(
            *args,
            kernel=launcher,
            out_shape=jax.ShapeDtypeStruct((g * out_m * out_n,), jnp.bfloat16),
            scalars=scalars,
            output_positions=[4],
        )
        return out.reshape(g, out_m, out_n)
    out_shape = [jax.ShapeDtypeStruct(f.shape, f.dtype) for f in flat] + [jax.ShapeDtypeStruct((1,), jnp.bfloat16)]
    outs = flydsl_call(
        *args,
        kernel=launcher,
        out_shape=out_shape,
        scalars=scalars,
        output_positions=[2 + i for i in range(n_parts)] + [4],
        input_output_aliases={2 + i: i for i in range(n_parts)},
    )
    new = tuple(o.reshape(p.shape) for o, p in zip(outs[:n_parts], parts))
    return new if isinstance(acc, (tuple, list)) else new[0]


# Which rows of C a scatter GEMM still stores: every row, only the rows it does not scatter, or none.
SCATTER_STORE_C = ("all", "unscattered", "none")


def _dst_row_i32(name: str, dst_row: jax.Array, total_m: int, q: int) -> jax.Array:
    """Validate a ``[M]`` scatter destination table for ``q`` destination rows and return it as int32.

    Entries outside ``[0, q)`` become ``-1`` (not scattered) before the int32 cast, so a wide integer such as
    ``2**32 + 5`` is dropped instead of wrapping to row 5.
    """
    if dst_row.shape != (total_m,) or not jnp.issubdtype(dst_row.dtype, jnp.integer):
        raise ValueError(f"{name}: dst_row must be a [M]={total_m} integer array, got {dst_row.shape} {dst_row.dtype}")
    ok = dst_row >= 0
    if q <= int(jnp.iinfo(dst_row.dtype).max):
        ok = ok & (dst_row < q)
    # Cast only in-range values, then mark the rest: -1 does not exist in an unsigned dtype.
    return jnp.where(ok, jnp.where(ok, dst_row, 0).astype(jnp.int32), -1)


def _scatter_args(name, total_m, n, dst_row, row_scale, dst, dst_rows, store_c):
    """Check the scatter-only arguments; returns ``(dst_row as int32, Q)``."""
    if store_c not in SCATTER_STORE_C:
        raise ValueError(f"{name}: store_c must be one of {SCATTER_STORE_C}, got {store_c!r}")
    if dst_rows is not None:
        try:
            dst_rows = operator.index(dst_rows)
        except TypeError:
            raise TypeError(f"{name}: dst_rows must be a static Python int, got {type(dst_rows).__name__}") from None
    if n % BLOCK_N:
        raise ValueError(f"{name}: N={n} must be a multiple of {BLOCK_N} for the scatter epilogue")
    if row_scale is not None and (row_scale.shape != (total_m,) or row_scale.dtype != jnp.float32):
        raise ValueError(f"{name}: row_scale must be float32 [M]={total_m}, got {row_scale.dtype}{row_scale.shape}")
    if dst is not None:
        if dst.dtype != jnp.bfloat16 or dst.ndim != 2 or dst.shape[1] != n:
            raise ValueError(f"{name}: dst must be bfloat16 [Q, N={n}], got {dst.dtype}{dst.shape}")
        if dst_rows is not None and dst_rows != dst.shape[0]:
            raise ValueError(f"{name}: dst_rows={dst_rows} does not match dst {dst.shape}")
        dst_rows = dst.shape[0]
    elif dst_rows is None:
        raise ValueError(f"{name}: pass dst or dst_rows")
    if dst_rows < 1:
        raise ValueError(f"{name}: dst needs at least one row, got {dst_rows}")
    if dst_rows * n * 2 >= 2**31 - 1:
        raise ValueError(f"{name}: dst [{dst_rows}, {n}] bf16 needs byte offsets past 2**31")
    return _dst_row_i32(name, dst_row, total_m, dst_rows), dst_rows


def _grouped_scatter(layout, a, b, group_offsets, dst_row, row_scale, dst, dst_rows, store_c, zero_outside_groups, group_m):
    from jax_flydsl.kernels.grouped_gemm.grouped_gemm_bf16 import _compile_grouped_bf16_scatter, m_tile_upper_bound

    name = f"grouped_gemm_bf16_{layout}_scatter"
    _check_bf16(name, a, b)
    k_axis = 1 if layout == "nn" else 2
    if a.ndim != 2 or b.ndim != 3 or b.shape[k_axis] != a.shape[1]:
        want = "[G, K, N]" if layout == "nn" else "[G, N, K]"
        raise ValueError(f"{name}: need a [M, K] and b {want}, got {a.shape} and {b.shape}")
    total_m, k = a.shape
    n = b.shape[2] if layout == "nn" else b.shape[1]
    group_offsets = checked_offsets(name, group_offsets, b.shape[0], total_m)
    if k % BLOCK_K or k < 2 * BLOCK_K:
        raise ValueError(f"{name}: K={k} must be a multiple of {BLOCK_K} and at least {2 * BLOCK_K}")
    dst_row, q = _scatter_args(name, total_m, n, dst_row, row_scale, dst, dst_rows, store_c)
    if group_m is None:
        group_m = 8 if k * n * 2 > 24 << 20 else 4

    g = b.shape[0]
    upper = m_tile_upper_bound(total_m, BLOCK_M, g)
    launcher = _compile_grouped_bf16_scatter(
        layout, upper, n, k, g, q, row_scale is not None, store_c,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, GROUP_M=group_m, xcd_band=32,
    )
    dst = jnp.zeros((q, n), jnp.bfloat16) if dst is None else dst
    # Launcher buffer slots: A 0, B 1, C 2, m_tiles 3, dst_row 4, row_scale 5, dst 6. dst is input 5 (the output C has
    # no input slot) and is aliased to output 1. row_scale is a one-element placeholder the kernel never reads
    # without a scale; C is one under store_c="none", where the kernel stores no C row.
    c_size = total_m * n if store_c != "none" else 1
    c, out = flydsl_call(
        a.reshape(-1),
        b.reshape(-1),
        _m_tile_table(group_offsets, upper),
        dst_row,
        jnp.zeros((1,), jnp.float32) if row_scale is None else row_scale,
        dst.reshape(-1),
        kernel=launcher,
        out_shape=(
            jax.ShapeDtypeStruct((c_size,), jnp.bfloat16),
            jax.ShapeDtypeStruct((q * n,), jnp.bfloat16),
        ),
        scalars={"c_n": n},
        output_positions=[2, 6],
        input_output_aliases={5: 1},
    )
    out = out.reshape(q, n)
    if store_c == "none":
        return None, out
    c = c.reshape(total_m, n)
    return (zero_outside(c, group_offsets) if store_c == "all" and zero_outside_groups else c), out


def grouped_gemm_bf16_nn_scatter(
    a: jax.Array,
    b: jax.Array,
    group_offsets: jax.Array,
    dst_row: jax.Array,
    *,
    row_scale: jax.Array | None = None,
    dst: jax.Array | None = None,
    dst_rows: int | None = None,
    store_c: str = "all",
    zero_outside_groups: bool = True,
) -> tuple[jax.Array | None, jax.Array]:
    """:func:`grouped_gemm_bf16_nn` with a row-scatter epilogue.

    Each computed row ``r`` (inside ``[group_offsets[0], group_offsets[-1])``) with ``dst_row[r]`` in ``[0, Q)`` is
    also written to ``dst[dst_row[r]] = bf16(f32(C[r]) * row_scale[r] + 0.0)``: the stored bf16 row of C, scaled in
    float32 and rounded once more (without ``row_scale``, the row of C with ``-0.0`` turned into ``+0.0``). The
    in-range entries of ``dst_row`` must be distinct (unchecked; a duplicate gives an undefined row). Not
    differentiable: ``jax.grad`` through it raises.

    Args:
        a, b, group_offsets: as for :func:`grouped_gemm_bf16_nn` (no ``row_index``). N must be a multiple of 256.
        dst_row: ``[M]`` integer destination row per row of ``a``; an entry outside ``[0, Q)`` is not scattered.
        row_scale: ``[M]`` float32 per-row scale, or None.
        dst: ``[Q, N]`` bf16, updated in place (aliased to the second output); rows nobody scatters to keep their
            values. Donate it to the enclosing ``jax.jit`` or carry it through a ``lax.scan``, otherwise XLA copies
            it first; under ``jax.vmap`` each batch element updates its own copy of ``dst``. With None a zero
            ``[dst_rows, N]`` buffer is used.
        dst_rows: Q when ``dst`` is None, a static int (each Q compiles its own kernel). ``Q * N * 2`` must stay
            below 2**31.
        store_c: "all" (C as :func:`grouped_gemm_bf16_nn` returns it, zero outside the groups), "unscattered"
            (only the rows inside the groups that are not scattered are defined) or "none" (C is not stored).
        zero_outside_groups: as for :func:`grouped_gemm_bf16_nn`; only matters for ``store_c="all"``.

    Returns:
        ``(C, dst)``: C is ``[M, N]`` bf16, or None for ``store_c="none"``; dst is ``[Q, N]`` bf16.
    """
    require_gfx950("grouped_gemm_bf16_nn_scatter")
    return _grouped_scatter(
        "nn", a, b, group_offsets, dst_row, row_scale, dst, dst_rows, store_c, zero_outside_groups, None
    )


def grouped_gemm_bf16_nt_scatter(
    a: jax.Array,
    b: jax.Array,
    group_offsets: jax.Array,
    dst_row: jax.Array,
    *,
    row_scale: jax.Array | None = None,
    dst: jax.Array | None = None,
    dst_rows: int | None = None,
    store_c: str = "all",
    zero_outside_groups: bool = True,
) -> tuple[jax.Array | None, jax.Array]:
    """:func:`grouped_gemm_bf16_nt` with the row-scatter epilogue of :func:`grouped_gemm_bf16_nn_scatter`.

    ``a`` is ``[M, K]``, ``b`` is ``[G, N, K]``; the other arguments and the result are as there.
    """
    require_gfx950("grouped_gemm_bf16_nt_scatter")
    return _grouped_scatter(
        "nt", a, b, group_offsets, dst_row, row_scale, dst, dst_rows, store_c, zero_outside_groups, 4
    )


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
