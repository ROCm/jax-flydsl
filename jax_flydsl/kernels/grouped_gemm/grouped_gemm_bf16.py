###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2025 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE).
###############################################################################

"""FlyDSL bf16 grouped GEMM: NT (forward), NN (data gradient) and variable-K (weight gradient).

Forked from Primus-Turbo primus_turbo/flydsl/grouped_gemm/grouped_gemm_bf16_kernel.py
(gfx950 path) at ff4898e. Local changes: the torch host wrappers are dropped
(jax_flydsl.ops.grouped_gemm_bf16 builds the tile table and launches through
flydsl_call), launcher buffer params are annotated ``fx.Tensor`` (flydsl_call needs
them to classify params), the NT/NN compiles are lru_cached like the wgrad one
already was, the persistent ``cap_cu`` grid is not supported, the NT/NN compiles
reject nt_vmcnt outside 0..3, the variable-K kernel ranks its dispatch order only
for up to 64 groups (one wave of lanes; past that the ranking mapped several tile
slots onto one group and left others unwritten), the NN and variable-K kernels can
gather their A rows through a row index (``gather_rows`` > 0; see
``_gather_row_offset``), and the variable-K tile takes an ``epilogue`` hook, which
``_compile_grouped_bf16_wgrad_accum`` uses to accumulate into a stacked float32
buffer instead of storing a bf16 gradient, and ``_compile_grouped_bf16_scatter``
builds the NN and NT kernels with the row-scatter store of ``scatter_epilogue``
passed to the tiles as ``store_factory``.

The variable-K kernel:

Computes ``out[g] = a[rows_g].T @ b[rows_g]`` for G groups, where A is
[M_total, OUT_M] and B is [M_total, OUT_N] (groups concatenated along the
reduction dim), ``group_k_offsets`` [G+1] int64 gives each group's row start,
and ``masked_k`` [G] int64 gives the per-group VALID row count so the padded
tail is never read.

Grid is exactly ``G * (OUT_M/BLOCK_M) * ceil(OUT_N/BLOCK_N)`` tiles; each WG
maps its pid -> (group_idx, block_m, block_n) and reads m_start/m_end from the
two index tables on-device (no CPU sync). A/B are rebased per group with an
int64 base offset and span, so a worst-case pool cannot wrap int32 before
``make_bf16_buffer_tensor_rebased`` clamps the span into the 32-bit HW
num_records field.

Shares the dense kernel's LDS layout and primitives; see gemm_bf16.py
for the 4-buffer pipeline / barrier rationale (identical here, except the K
loop is chunked because K is a runtime value).
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as _std_arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.primitive import get_iter as _get_iter
from flydsl.expr.primitive import ptrtoint as _ptrtoint
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import ArithValue

from jax_flydsl.kernels.gemm_bf16 import (
    _make_shared_storage,
    check_nt_vmcnt,
    gemm_bf16_nn_tile,
    gemm_bf16_nt_tile,
)
from jax_flydsl.kernels import buffer_ops as _buffer_ops
from jax_flydsl.kernels.buffer_ops import create_llvm_ptr, get_element_ptr
from jax_flydsl.kernels.gemm_helper import (
    BLOCK_K,
    G2SLoader,
    Mfma16x16x32,
    S2RLoaderTr16x32Bf16Wide,
    StoreCBf16,
    _readfirstlane_i32,
    compute_global_swizzle_nn_bf16_wide,
    emit_for,
    emit_if_then,
    group_m_tile_decode,
    make_bf16_buffer_tensor_rebased,
    make_bf16_fp16_tile_tensor,
    make_row_band_resource,
    make_value_attrs,
    wait_barrier,
    wave_lane_with_rank,
    wave_rank_desc_stable,
    xcd_band_remap_pid,
)
from jax_flydsl.kernels.prims import _i64


def _load_i32(base, offset):
    """Scalar i32 table read at element `offset` off an int64 base pointer."""
    ptr = create_llvm_ptr(base + _i64(offset) * _std_arith.constant(fx.T.i64, 4))
    return ArithValue(_llvm.load(ir.IntegerType.get_signless(32), ptr))


def _load_i32_global(base, offset):
    """Per-lane i32 read from a global (addrspace 1) pointer: a global_load that counts only on vmcnt, where a
    flat load would also hold lgkmcnt and stall the LDS reads waited on around it."""
    ptr = create_llvm_ptr(base + _i64(offset) * _std_arith.constant(fx.T.i64, 4), 1)
    return ArithValue(_llvm.load(ir.IntegerType.get_signless(32), ptr), signed=True)


def _load_i64_as_i32(base, offset):
    # load global i64 at base[offset] and truncate to i32
    ptr = create_llvm_ptr(base, 1)  # global address space
    idx = fx.as_ir_value(offset)
    if isinstance(idx.type, ir.IndexType):
        idx = _std_arith.IndexCastOp(fx.T.i64, idx).result
    elif isinstance(idx.type, ir.IntegerType) and idx.type.width < 64:
        idx = _std_arith.ExtSIOp(fx.T.i64, idx).result
    byte_off = _std_arith.MulIOp(idx, _std_arith.constant(fx.T.i64, 8)).result
    elem = get_element_ptr(ptr, byte_offset=byte_off, elem_type=fx.T.i8)
    val = _llvm.LoadOp(fx.T.i64, elem, ordering=_llvm.AtomicOrdering.monotonic, alignment=8)
    trunc = _std_arith.TruncIOp(fx.T.i32, val.result)
    return ArithValue(trunc.result, signed=True)


def _gather_row_offset(ri_base, first, live, total_m, n_src, row_pitch):
    """``local -> element offset`` of gathered row ``row_index[first + local]`` in a ``[n_src, row_pitch]`` source.

    Rows with ``local >= live``, and indices outside ``[0, n_src)``, map to ``n_src * row_pitch``: past the source
    buffer's records, so the buffer load returns zeros. The index read is clamped to ``total_m - 1`` so a tail tile
    never reads past ``row_index`` itself. Module level so the AST rewriter leaves it alone."""

    def row_offset(local):
        return gather_offset(load_index(local), local)

    def load_index(local):
        """Issue the index load only. Keep its arithmetic away from the issue point: anything computed from the
        loaded value right there makes the compiler drain every load in flight behind it (vmcnt is in order)."""
        pos = first + local
        return _load_i32_global(ri_base, arith.select(pos < fx.Int32(total_m), pos, fx.Int32(total_m - 1)))

    def gather_offset(ridx, local):
        ok = arith.andi(local < live, arith.andi(ridx >= fx.Int32(0), ridx < fx.Int32(n_src)))
        return arith.select(ok, ridx * fx.Int32(row_pitch), fx.Int32(n_src * row_pitch))

    row_offset.load_index = load_index
    row_offset.gather_offset = gather_offset
    return row_offset


def wgrad_gather_lanes(lane_id, wave_id, n_steps):
    """(token row within a 64-row K step, column per G2S step) of each lane's A load in the variable-K kernel.

    Mirrors ``compute_global_swizzle_nn_bf16_wide`` for 8 waves: step ``s`` covers k-row ``ks8 * 8 + kloc`` and
    columns ``n64 * 64 + n_in`` with ``idx = wave + 8 s``, so ``ks8 = wave`` for every step and a lane reads one
    token row per K step. Module level so the AST rewriter leaves the trace-time loop alone."""
    kloc = (lane_id // 2) % 8
    n_in = (lane_id // 16) * 16 + (lane_id % 2) * 8
    krow = wave_id * 8 + kloc
    cols = [step * 64 + n_in for step in range(n_steps)]
    return krow, cols


def gathered_load(loader, cols, row_off, lds_dst, col_off):
    """One gathered A G2S: per-lane offsets ``row_off + col`` and the wave-uniform column base on the soffset."""
    loader.gl_offsets = [row_off + c for c in cols]
    loader.load(lds_dst, col_off)


def _i32_slot():
    return fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Int32)


def _slot_store(slot, value):
    fx.memref_store_vec(Vec.from_elements([value], fx.Int32), slot)


def _slot_load(slot):
    return Vec(fx.memref_load_vec(slot))[0]


def check_gather_extent(n_src, row_pitch):
    """Gathered offsets are i32 element offsets and the source SRD's record count is 32-bit bytes."""
    if n_src * row_pitch * 2 >= 1 << 32 or n_src * row_pitch + row_pitch >= 1 << 31:
        raise ValueError(f"gather source [{n_src}, {row_pitch}] is too large for 32-bit buffer offsets")


def _tail_quad_conds(q_row, q_col, out_m, out_n, half_m, half_n, mask_m, mask_n):
    """Liveness of each (A half, B half) quadrant, or None on an axis that tiles exactly.
    A run starting past the output extent is masked away at store time, so skip its MFMA.
    Module level: inside the kernel body a plain ``if`` is rewritten into device control flow."""
    a = (q_row < out_m, q_row + half_m < out_m) if mask_m else (None, None)
    b = (q_col < out_n, q_col + half_n < out_n) if mask_n else (None, None)
    conds = {}
    for i in range(2):
        for j in range(2):
            parts = [p for p in (a[i], b[j]) if p is not None]
            conds[i, j] = arith.andi(*parts) if len(parts) == 2 else (parts[0] if parts else None)
    return conds


# bf16 and fp16 run the same pipeline; only the mfma operand format differs.


def _grid_x(total_tiles: int, cap_cu: int) -> int:
    # Upstream reads the CU count through torch to size a capped persistent grid.
    if cap_cu > 0:
        raise NotImplementedError("cap_cu (persistent grid) is not supported in jax-flydsl")
    return total_tiles


# The variable-K kernel ranks its groups in one wave, one group per lane: wave_rank_desc_stable reads lane i for
# entry i, and wave_lane_with_rank finds the lane holding a rank. Past one wave of groups neither holds.
RANK_MAX_GROUPS = 64


def _rank_groups_by_k(gk_base, G):
    """Descending rank of each group's row count, so the longest groups are dispatched first; one group per lane.

    None for more than ``RANK_MAX_GROUPS`` groups: those dispatch in group order. Module level so the kernel's AST
    rewriter leaves the Python ``if`` alone."""
    if G > RANK_MAX_GROUPS:
        return None
    lane = fx.Int32(fx.thread_idx.x) % fx.Int32(64)
    in_g = lane < fx.Int32(G)
    k_lane = _load_i32(gk_base, arith.select(in_g, lane, fx.Int32(0)) * fx.Int32(2))
    return wave_rank_desc_stable(arith.select(in_g, k_lane, fx.Int32(-1)), lane, G)


def _group_of_slot(order_rank, slot):
    """The group dispatched in position ``slot``: the one ranked ``slot``, or ``slot`` itself without a ranking."""
    return slot if order_rank is None else wave_lane_with_rank(order_rank, slot)


def m_tile_upper_bound(total_m: int, block_m: int, groups: int) -> int:
    """Tiles the M axis can need, from the shape alone: cutting at expert boundaries costs at
    most one short tile per expert, so this holds for any group lengths."""
    return (total_m + block_m - 1) // block_m + groups


@ASTRewriter.transform
def grouped_gemm_bf16_variable_k_tile(
    A,
    B,
    C,
    group_idx,
    block_m,
    block_n,
    m_start,
    m_end,
    lds,
    out_m_rt,
    out_n_rt,
    *,
    G,
    OUT_M,
    OUT_N,
    BLOCK_M,
    BLOCK_N,
    persistent=False,
    ab_ty=fx.BFloat16,
    out_fp16=False,
    c_cache_modifier=0,
    trans_c=False,
    lds_chunk_stride=1152,
    mask_m=None,
    gather_index=None,
    gather_rows=0,
    total_m=0,
    epilogue=None,
):
    """``gather_rows`` > 0: ``A`` is a ``[gather_rows, OUT_M]`` source and token row ``t`` of the group reads source
    row ``row_index[m_start + t]`` (``gather_index`` is the int64 base of that s32[total_m] table); an index outside
    ``[0, gather_rows)`` reads zeros. The row offsets change every 64-row K step, so each is loaded two steps ahead.

    ``epilogue``: None, or the caller's store in place of the bf16 store into ``C`` (``C`` is then unused);
    see ``_acc_epilogue``. Untransposed only."""
    CHUNK = 4
    GATHER = gather_rows > 0
    WGRAD_WAVES = 8  # fixed 8 waves per block
    assert BLOCK_M >= 128 and BLOCK_N >= 64 and BLOCK_M % 128 == 0 and BLOCK_N % 64 == 0
    N_TILES_A = BLOCK_M // 128
    # A ragged OUT_M over-launches the last M block; a partitioned launch passes mask_m itself.
    MASK_M = (OUT_M % BLOCK_M != 0) if mask_m is None else mask_m
    MASK_N = OUT_N % BLOCK_N != 0
    LDS_BLOCK_M = BLOCK_M // 2
    LDS_BLOCK_N = BLOCK_N // 2
    N_LDS_STEPS_A = (BLOCK_M // 16) // WGRAD_WAVES
    N_LDS_STEPS_B = (BLOCK_N // 16) // WGRAD_WAVES
    N_WAVE_N = WGRAD_WAVES // 2

    lane_id = fx.thread_idx.x % 64
    wave_id = fx.thread_idx.x // 64
    wave_m = wave_id // N_WAVE_N
    wave_n = wave_id % N_WAVE_N

    group_tokens = m_end - m_start
    bf16_ir = fx.BFloat16.ir_type
    # base offset and per-group span (group_tokens * OUT * 2 bytes) can both exceed
    # int32 for a worst-case pool; compute in int64 so the span does not wrap before
    # make_bf16_buffer_tensor_rebased clamps it to the 32-bit HW num_records field.
    a_base_off = _i64(m_start) * fx.Int64(OUT_M * 2)
    b_base_off = _i64(m_start) * fx.Int64(OUT_N * 2)
    a_span = _i64(group_tokens) * _i64(out_m_rt) * fx.Int64(2)
    b_span = _i64(group_tokens) * _i64(out_n_rt) * fx.Int64(2)
    if const_expr(GATHER):
        # The whole source: a gathered row can be any of its rows. B keeps the group rebase, so its K tail reads 0.
        gA = make_bf16_buffer_tensor_rebased(A, bf16_ir, fx.Int64(0), fx.Int64(gather_rows * OUT_M * 2))
    else:
        gA = make_bf16_buffer_tensor_rebased(A, bf16_ir, a_base_off, a_span)
    gB = make_bf16_buffer_tensor_rebased(B, bf16_ir, b_base_off, b_span)
    a_div = fx.logical_divide(gA, fx.make_layout(1, 1))
    b_div = fx.logical_divide(gB, fx.make_layout(1, 1))

    gl_off_a = compute_global_swizzle_nn_bf16_wide(lane_id, wave_id, OUT_M, N_LDS_STEPS_A)
    gl_off_b = compute_global_swizzle_nn_bf16_wide(lane_id, wave_id, OUT_N, N_LDS_STEPS_B)

    a0_off = block_m * BLOCK_M
    a1_off = a0_off + LDS_BLOCK_M
    b0_off = block_n * BLOCK_N
    b1_off = b0_off + LDS_BLOCK_N
    a_k_step = fx.Int32(BLOCK_K) * out_m_rt
    b_k_step = fx.Int32(BLOCK_K) * out_n_rt
    if const_expr(GATHER):
        assert WGRAD_WAVES == 8
        a_krow, a_cols = wgrad_gather_lanes(lane_id, wave_id, N_LDS_STEPS_A)
        a_row_off = _gather_row_offset(gather_index, m_start, group_tokens, total_m, gather_rows, OUT_M)
        # Row offsets of K steps k+1 and k+2, carried across the runtime chunk loop.
        a_next_rows = [_i32_slot(), _i32_slot()]

    NTA16 = N_TILES_A * 2
    NTB16 = (BLOCK_N // 16) // (2 * N_WAVE_N)
    N_ACCUMS16 = NTA16 * NTB16
    mfma = Mfma16x16x32(NTA16, NTB16, ab_ty)
    a_s2r = S2RLoaderTr16x32Bf16Wide(wave_m, NTA16, chunk_stride=lds_chunk_stride)
    b_s2r = S2RLoaderTr16x32Bf16Wide(wave_n, NTB16, chunk_stride=lds_chunk_stride)
    ACC_VEC_N = 4
    N_ACCUMS_EFF = N_ACCUMS16
    a_g2s = G2SLoader(a_div, gl_off_a, N_LDS_STEPS_A, bf16_ir, wave_id, chunk_stride=lds_chunk_stride)
    b_g2s = G2SLoader(b_div, gl_off_b, N_LDS_STEPS_B, bf16_ir, wave_id, chunk_stride=lds_chunk_stride)
    out_ty = fx.Float16 if out_fp16 else fx.BFloat16
    assert epilogue is None or not trans_c, "an epilogue takes the untransposed tile"
    if const_expr(epilogue is not None):
        store_c = None
    elif const_expr(trans_c):
        store_c = StoreCBf16(C, G * OUT_N, OUT_M, out_ty, cache_modifier=c_cache_modifier)
    else:
        store_c = StoreCBf16(C, G * OUT_M, OUT_N, out_ty, cache_modifier=c_cache_modifier)

    acc00 = [fx.make_rmem_tensor(fx.make_layout(ACC_VEC_N, 1), fx.Float32) for _ in range(N_ACCUMS_EFF)]
    acc01 = [fx.make_rmem_tensor(fx.make_layout(ACC_VEC_N, 1), fx.Float32) for _ in range(N_ACCUMS_EFF)]
    acc10 = [fx.make_rmem_tensor(fx.make_layout(ACC_VEC_N, 1), fx.Float32) for _ in range(N_ACCUMS_EFF)]
    acc11 = [fx.make_rmem_tensor(fx.make_layout(ACC_VEC_N, 1), fx.Float32) for _ in range(N_ACCUMS_EFF)]
    for quad in (acc00, acc01, acc10, acc11):
        for reg in quad:
            fx.memref_store_vec(mfma.zero_value, reg)

    # Predicate the over-launched quadrants behind one wave-uniform branch, not a second tile class.
    quad_live = _tail_quad_conds(
        block_m * BLOCK_M + wave_m * (NTA16 * 16),
        block_n * BLOCK_N + wave_n * (NTB16 * 16),
        OUT_M,
        OUT_N,
        LDS_BLOCK_M,
        LDS_BLOCK_N,
        MASK_M,
        MASK_N,
    )

    def _mma_quad(acc, a, b, cond):
        """One accumulator quadrant, skipped whole when its output rows/columns are masked."""

        def _do():
            c = [Vec(fx.memref_load_vec(r)) for r in acc]
            c = mfma.call(a, b, c)
            for idx in range_constexpr(len(acc)):
                fx.memref_store_vec(c[idx], acc[idx])

        if const_expr(cond is None):
            _do()
        else:
            emit_if_then(cond, _do)

    # An empty expert only has to store zero accumulators, so the whole fetch pipeline is skipped.
    def _prologue_gather():
        # The index loads were issued before this branch, ahead of every data load the drains below count.
        r0 = a_row_off.gather_offset(a_first_idx[0], a_krow)
        r1 = a_row_off.gather_offset(a_first_idx[1], fx.Int32(BLOCK_K) + a_krow)
        wait_barrier(0)
        b_g2s.load(lds.B_lds_cur_0, b0_off + 0 * b_k_step)
        gathered_load(a_g2s, a_cols, r0, lds.A_lds_cur_0, a0_off)
        b_g2s.load(lds.B_lds_cur_1, b1_off + 0 * b_k_step)
        gathered_load(a_g2s, a_cols, r0, lds.A_lds_cur_1, a1_off)
        if const_expr(persistent):
            rocdl.s_barrier()
        elif wave_m == 1:
            rocdl.s_barrier()
        wait_barrier(N_LDS_STEPS_A + N_LDS_STEPS_B)
        b_g2s.load(lds.B_lds_next_0, b0_off + 1 * b_k_step)
        gathered_load(a_g2s, a_cols, r1, lds.A_lds_next_0, a0_off)
        b_g2s.load(lds.B_lds_next_1, b1_off + 1 * b_k_step)
        wait_barrier(N_LDS_STEPS_A + 2 * N_LDS_STEPS_B)

    def _prologue():
        wait_barrier(0)
        b_g2s.load(lds.B_lds_cur_0, b0_off + 0 * b_k_step)
        a_g2s.load(lds.A_lds_cur_0, a0_off + 0 * a_k_step)
        b_g2s.load(lds.B_lds_cur_1, b1_off + 0 * b_k_step)
        a_g2s.load(lds.A_lds_cur_1, a1_off + 0 * a_k_step)
        # Divergent only holds for one tile per WG; a persistent loop needs every wave to
        # stop before the next tile's g2s reuses this LDS. Cf. dense_mma_pipeline_bf16.
        if const_expr(persistent):
            rocdl.s_barrier()
        elif wave_m == 1:
            rocdl.s_barrier()
        wait_barrier(N_LDS_STEPS_A + N_LDS_STEPS_B)
        b_g2s.load(lds.B_lds_next_0, b0_off + 1 * b_k_step)
        a_g2s.load(lds.A_lds_next_0, a0_off + 1 * a_k_step)
        b_g2s.load(lds.B_lds_next_1, b1_off + 1 * b_k_step)
        wait_barrier(N_LDS_STEPS_A + 2 * N_LDS_STEPS_B)

    if const_expr(GATHER):
        # K steps 0-2 in one round trip: one exposed index latency per tile.
        a_first_idx = [a_row_off.load_index(fx.Int32(step * BLOCK_K) + a_krow) for step in range_constexpr(3)]
        emit_if_then(group_tokens > 0, _prologue_gather)
        _slot_store(a_next_rows[0], a_first_idx[1])
        _slot_store(a_next_rows[1], a_first_idx[2])
    else:
        emit_if_then(group_tokens > 0, _prologue)

    k_iters = (group_tokens + (BLOCK_K - 1)) // BLOCK_K
    n_chunks = (k_iters + (CHUNK - 1)) // CHUNK

    # nested to isolate Python-level buffer rotation from the runtime chunk loop
    def _chunk(chunk_iv, live):
        chunk_idx = ArithValue(chunk_iv)
        a_cur0, a_cur1 = lds.A_lds_cur_0, lds.A_lds_cur_1
        a_next0, a_next1 = lds.A_lds_next_0, lds.A_lds_next_1
        b_cur0, b_cur1 = lds.B_lds_cur_0, lds.B_lds_cur_1
        b_next0, b_next1 = lds.B_lds_next_0, lds.B_lds_next_1
        for j in range_constexpr(CHUNK):
            k = chunk_idx * CHUNK + j
            # 4-buffer pipelined body: interleave s2r/g2s with the 4 mfma quadrants
            b0 = b_s2r.load(b_cur0)
            a0 = a_s2r.load(a_cur0)
            if const_expr(GATHER):
                # Raw indices of steps k+1 and k+2, loaded one and two steps back; offsets are formed here.
                i_k1 = _slot_load(a_next_rows[0])
                i_k2 = _slot_load(a_next_rows[1])
                r_k1 = a_row_off.gather_offset(i_k1, (k + 1) * BLOCK_K + a_krow)
                gathered_load(a_g2s, a_cols, r_k1, a_next1, a1_off)
            else:
                a_g2s.load(a_next1, a1_off + (k + 1) * a_k_step)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)
            _mma_quad(acc00, a0, b0, live[0, 0])
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            b1 = b_s2r.load(b_cur1)
            # Refilling b_cur0 here is safe only because S2RLoaderTr16x32Bf16Wide drains its own LDS reads
            # (lgkmcnt(0) inside the asm block): the b0 reads above are complete before the barrier before this.
            # A loader whose reads the backend waits on lazily would reopen the Primus-Turbo #724 window here.
            b_g2s.load(b_cur0, b0_off + (k + 2) * b_k_step)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)
            _mma_quad(acc01, a0, b1, live[0, 1])
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            a1 = a_s2r.load(a_cur1)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)
            _mma_quad(acc10, a1, b0, live[1, 0])
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            # Both k+2 refills sit in the last phase, most-urgent first; issuing earlier only ages the line.
            if const_expr(GATHER):
                gathered_load(a_g2s, a_cols, a_row_off.gather_offset(i_k2, (k + 2) * BLOCK_K + a_krow), a_cur0, a0_off)
            else:
                a_g2s.load(a_cur0, a0_off + (k + 2) * a_k_step)
            b_g2s.load(b_cur1, b1_off + (k + 2) * b_k_step)
            wait_barrier(2 * N_LDS_STEPS_A + N_LDS_STEPS_B)
            if const_expr(GATHER):
                # Step k+3's rows, issued after the drain so it never weakens it; read two phases on.
                _slot_store(a_next_rows[0], i_k2)
                _slot_store(a_next_rows[1], a_row_off.load_index((k + 3) * BLOCK_K + a_krow))
            rocdl.sched_barrier(0)
            _mma_quad(acc11, a1, b1, live[1, 1])
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            a_cur0, a_next0 = a_next0, a_cur0
            a_cur1, a_next1 = a_next1, a_cur1
            b_cur0, b_next0 = b_next0, b_cur0
            b_cur1, b_next1 = b_next1, b_cur1

    # Only ragged boundary tiles branch, and on a workgroup-uniform test so barriers stay matched.
    all_live = {key: None for key in quad_live}
    interior, boundary = None, None
    if const_expr(MASK_M):
        interior = (block_m + 1) * BLOCK_M <= fx.Int32(OUT_M)
        boundary = (block_m + 1) * BLOCK_M > fx.Int32(OUT_M)
    if const_expr(MASK_N):
        n_in = (block_n + 1) * BLOCK_N <= fx.Int32(OUT_N)
        n_bd = (block_n + 1) * BLOCK_N > fx.Int32(OUT_N)
        interior = n_in if interior is None else arith.andi(interior, n_in)
        boundary = n_bd if boundary is None else arith.ori(boundary, n_bd)

    def _loop(live):
        emit_for(n_chunks, lambda iv: _chunk(iv, live))

    if const_expr(interior is None):
        _loop(all_live)
    else:
        emit_if_then(interior, lambda: _loop(all_live))
        emit_if_then(boundary, lambda: _loop(quad_live))

    c00 = [Vec(fx.memref_load_vec(reg)) for reg in acc00]
    c01 = [Vec(fx.memref_load_vec(reg)) for reg in acc01]
    c10 = [Vec(fx.memref_load_vec(reg)) for reg in acc10]
    c11 = [Vec(fx.memref_load_vec(reg)) for reg in acc11]

    if const_expr(epilogue is not None):
        # The caller's store: the two row bands (c00|c01 and c10|c11), each split into its two column halves.
        epilogue(
            ((c00, c01), (c10, c11)),
            group_idx,
            block_m * BLOCK_M + wave_m * (NTA16 * 16),
            block_n * BLOCK_N + wave_n * (NTB16 * 16),
            NTA16,
            NTB16,
        )
    elif const_expr(trans_c):
        local_m = block_m * BLOCK_M + wave_m * (NTA16 * 16)
        local_n = block_n * BLOCK_N + wave_n * (NTB16 * 16)
        for cfrag, q_row, q_col in (
            (c00, local_m, local_n),
            (c01, local_m, local_n + LDS_BLOCK_N),
            (c10, local_m + LDS_BLOCK_M, local_n),
            (c11, local_m + LDS_BLOCK_M, local_n + LDS_BLOCK_N),
        ):
            for i in range_constexpr(NTA16):
                for j in range_constexpr(NTB16):
                    store_c.store_trans16(
                        [cfrag[i * NTB16 + j]],
                        group_idx,
                        q_row + i * 16,
                        q_col + j * 16,
                        OUT_M,
                        OUT_N,
                        mask_m=MASK_M,
                    )
    else:
        base_row = group_idx * OUT_M + block_m * BLOCK_M + wave_m * (NTA16 * 16)
        row_bound = (group_idx + 1) * OUT_M
        base_col = block_n * BLOCK_N + wave_n * (NTB16 * 16)
        # Both column halves share the band SRD and every row address; only the store immediate differs.
        for cfrags, q_row in (((c00, c01), base_row), ((c10, c11), base_row + LDS_BLOCK_M)):
            store_c.store_band16(cfrags, q_row, base_col, LDS_BLOCK_N, NTA16, NTB16, row_bound, mask_n=MASK_N)


@functools.lru_cache(maxsize=64)
def _compile_grouped_bf16_wgrad(
    OUT_M,
    OUT_N,
    G,
    BLOCK_M=256,
    BLOCK_N=256,
    num_xcd=8,
    waves_per_eu=2,
    agpr_alloc=0,
    ab_ty=fx.BFloat16,
    out_fp16=False,
    trans_c=False,
    # One padded chunk splits the tr16 reader's four lane groups off a single bank half: 128 mod 256.
    lds_chunk_stride=1152,
    group_m=1,
    xcd_band=24,
    cap_cu=0,
    gather_rows=0,
    total_m=0,
):
    """``gather_rows`` > 0 compiles the gathered-A variant: the launcher takes an extra ``row_index`` s32[total_m]
    after ``masked_k``, and ``A`` is the ``[gather_rows, OUT_M]`` source whose row ``row_index[r]`` stands for
    token row ``r`` (zeros for an index outside ``[0, gather_rows)``)."""
    # See _compile_grouped_bf16_nt: cap_cu = 0 keeps the tuned one-tile-per-WG launch.
    persistent = cap_cu > 0
    N_BLOCKS_M = (OUT_M + BLOCK_M - 1) // BLOCK_M
    N_BLOCKS_N = (OUT_N + BLOCK_N - 1) // BLOCK_N
    TILES_PER_GROUP = N_BLOCKS_M * N_BLOCKS_N
    TOTAL = G * TILES_PER_GROUP
    # A ragged OUT_M over-launches the last M block; its tail rows are dropped at store time.
    MASK_M = N_BLOCKS_M * BLOCK_M > OUT_M
    SharedStorage = _make_shared_storage(BLOCK_M, BLOCK_N, chunk_stride=lds_chunk_stride)
    GATHER = gather_rows > 0
    if GATHER:
        assert total_m > 0
        check_gather_extent(gather_rows, OUT_M)

    # _grid_x rejects cap_cu > 0, so every launch is one tile per WG. _body is shared by the plain and the
    # gathered kernel and is not AST-rewritten, so it holds no device control flow of its own.
    grid = (_grid_x(TOTAL, cap_cu), 1, 1)

    def _body(A, B, C, group_k_offsets, masked_k, row_index, out_m_rt, out_n_rt):
        _ = str(fx.thread_idx.x)
        go_base = fx.Int64(_ptrtoint(_get_iter(group_k_offsets)))
        gk_base = fx.Int64(_ptrtoint(_get_iter(masked_k)))
        ri_base = fx.Int64(_ptrtoint(_get_iter(row_index))) if GATHER else None
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        # Dispatch order ranked in the prologue by a lane-resident descending rank, not a host argsort.
        # Tile-independent, so it is hoisted above the persistent loop and ranked once.
        order_rank = _rank_groups_by_k(gk_base, G)

        # Free function for the same ast-rewriter reason as the NT kernel.
        def _do_tile(pid):
            # Band-cyclic XCD assignment: runs short enough to stay inside one expert, so skew spreads.
            tile = xcd_band_remap_pid(pid, TOTAL, num_xcd, xcd_band)
            group_idx = _group_of_slot(order_rank, tile // TILES_PER_GROUP)
            local_tile = tile % TILES_PER_GROUP
            if const_expr(trans_c):
                block_n, block_m = group_m_tile_decode(local_tile, N_BLOCKS_N, N_BLOCKS_M, group_m)
            else:
                block_m, block_n = group_m_tile_decode(local_tile, N_BLOCKS_M, N_BLOCKS_N, group_m)
            m_start = _load_i64_as_i32(go_base, group_idx)
            m_end = m_start + _load_i64_as_i32(gk_base, group_idx)
            grouped_gemm_bf16_variable_k_tile(
                A,
                B,
                C,
                group_idx,
                block_m,
                block_n,
                m_start,
                m_end,
                lds,
                out_m_rt,
                out_n_rt,
                G=G,
                OUT_M=OUT_M,
                OUT_N=OUT_N,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                ab_ty=ab_ty,
                out_fp16=out_fp16,
                trans_c=trans_c,
                lds_chunk_stride=lds_chunk_stride,
                mask_m=MASK_M,
                persistent=persistent,
                gather_index=ri_base,
                gather_rows=gather_rows,
                total_m=total_m,
            )

        _do_tile(fx.block_idx.x)

    if GATHER:

        @flyc.kernel(known_block_size=[512, 1, 1])
        def kernel_grouped_variable_k_gather(
            A: fx.Tensor,
            B: fx.Tensor,
            C: fx.Tensor,
            group_k_offsets: fx.Tensor,
            masked_k: fx.Tensor,
            row_index: fx.Tensor,
            out_m_rt: fx.Int32,
            out_n_rt: fx.Int32,
        ):
            _body(A, B, C, group_k_offsets, masked_k, row_index, out_m_rt, out_n_rt)

        @flyc.jit
        def launch_grouped_variable_k_gather(
            A: fx.Tensor,
            B: fx.Tensor,
            C: fx.Tensor,
            group_k_offsets: fx.Tensor,
            masked_k: fx.Tensor,
            row_index: fx.Tensor,
            out_m_rt: fx.Int32,
            out_n_rt: fx.Int32,
            stream: fx.Stream,
        ):
            attrs = make_value_attrs(waves_per_eu, agpr_alloc, "512,512")
            kernel_grouped_variable_k_gather(
                A, B, C, group_k_offsets, masked_k, row_index, out_m_rt, out_n_rt, value_attrs=attrs
            ).launch(grid=grid, block=(512, 1, 1), stream=stream)

        return launch_grouped_variable_k_gather

    @flyc.kernel(known_block_size=[512, 1, 1])
    def kernel_grouped_variable_k(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        group_k_offsets: fx.Tensor,
        masked_k: fx.Tensor,
        out_m_rt: fx.Int32,
        out_n_rt: fx.Int32,
    ):
        _body(A, B, C, group_k_offsets, masked_k, None, out_m_rt, out_n_rt)

    @flyc.jit
    def launch_grouped_variable_k(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        group_k_offsets: fx.Tensor,
        masked_k: fx.Tensor,
        out_m_rt: fx.Int32,
        out_n_rt: fx.Int32,
        stream: fx.Stream,
    ):
        kernel_grouped_variable_k(
            A,
            B,
            C,
            group_k_offsets,
            masked_k,
            out_m_rt,
            out_n_rt,
            value_attrs=make_value_attrs(waves_per_eu, agpr_alloc, "512,512"),
        ).launch(grid=grid, block=(512, 1, 1), stream=stream)

    return launch_grouped_variable_k


# Weight-gradient accumulation modes of ``_compile_grouped_bf16_wgrad_accum``, per [G, OUT_M, OUT_N] layer slab of a
# stacked float32 accumulator: "init" stores the gradient, "accum" adds it to what the slab holds (beta = 1), "final"
# leaves the slab alone and writes slab + gradient in bf16 to a separate [G, OUT_M, OUT_N] output.
ACC_MODES = ("init", "accum", "final")


def _acc_epilogue(acc_bases, d_base, layer, *, G, OUT_M, OUT_N, n_parts, mode, round_bf16, lds_block_m, lds_block_n,
                  mask_n):
    """The variable-K tile's store for ``_compile_grouped_bf16_wgrad_accum``.

    The accumulator is ``n_parts`` float32 buffers [L, G, OUT_M, OUT_N / n_parts], part p holding output columns
    [p * PW, (p + 1) * PW): a tile never straddles two parts (PW is a BLOCK_N multiple), so the part is picked once per
    tile on a wave-uniform test. Each row band gets a buffer resource re-based in 64-bit arithmetic and bounded by its
    slab's last row, so rows past OUT_M are dropped by the hardware bounds check. ``round_bf16`` rounds the tile's
    float32 sum to bf16 before the add, which makes every mode bit-identical to the bf16 kernel followed by an XLA
    float32 add. Module level so the kernel's AST rewriter leaves its Python control flow alone."""
    pw = OUT_N // n_parts
    lane = fx.thread_idx.x % 64
    lane_col = lane % 16
    lane_row = (lane // 16) * 4

    def store(bands, group_idx, row0, col0, nta, ntb):
        if n_parts == 1:
            src_base, pcol0 = acc_bases[0], col0
        else:
            in0 = col0 < fx.Int32(pw)
            src_base = arith.select(in0, acc_bases[0], acc_bases[1])
            pcol0 = ArithValue(arith.select(in0, col0, col0 - fx.Int32(pw)), signed=True)
        slab = layer * fx.Int32(G) + group_idx
        for band_row, frags in ((0, bands[0]), (lds_block_m, bands[1])):
            acc_rsrc = make_row_band_resource(
                src_base, slab * fx.Int32(OUT_M) + row0 + band_row, (slab + 1) * fx.Int32(OUT_M), pw, 4
            )
            keys = [
                (ti, r, q, j)
                for ti in range(nta)
                for r in range(4)
                for q in range(len(frags))
                for j in range(ntb)
            ]

            def col_in_part(q, j):
                return pcol0 + (q * lds_block_n + j * 16) + lane_col

            def acc_off(ti, r, q, j):
                return (lane_row + (ti * 16 + r)) * fx.Int32(pw) + col_in_part(q, j)

            def col_ok(q, j):
                return col_in_part(q, j) < fx.Int32(pw) if mask_n else None

            prev = {}
            if mode != "init":
                # Every read-back is in flight before the first add waits on one.
                for key in keys:
                    prev[key] = _buffer_ops.buffer_load(
                        acc_rsrc, acc_off(*key), vec_width=1, dtype=fx.Float32.ir_type, mask=col_ok(*key[2:])
                    )
            if mode == "final":
                d_rsrc = make_row_band_resource(
                    d_base, group_idx * fx.Int32(OUT_M) + row0 + band_row, (group_idx + 1) * fx.Int32(OUT_M), OUT_N, 2
                )
            for ti, r, q, j in keys:
                val = Vec(frags[q][ti * ntb + j])[r]
                if round_bf16:
                    val = val.to(fx.BFloat16).to(fx.Float32)
                if mode != "init":
                    val = fx.Float32(prev[ti, r, q, j]) + val
                if mode == "final":
                    d_off = (lane_row + (ti * 16 + r)) * fx.Int32(OUT_N) + col0 + (q * lds_block_n + j * 16) + lane_col
                    _buffer_ops.buffer_store(val.to(fx.BFloat16), d_rsrc, d_off, mask=col_ok(q, j))
                else:
                    _buffer_ops.buffer_store(val, acc_rsrc, acc_off(ti, r, q, j), mask=col_ok(q, j))

    return store


def check_acc_extent(L, G, OUT_M, BLOCK_M):
    """The accumulator's row index ``(layer * G + group) * OUT_M + row`` is formed in int32 before the 64-bit re-base."""
    if L * G * OUT_M + BLOCK_M >= 1 << 31:
        raise ValueError(f"accumulator [{L}, {G}, {OUT_M}, ...] has too many rows for 32-bit row indices")


@functools.lru_cache(maxsize=64)
def _compile_grouped_bf16_wgrad_accum(
    OUT_M,
    OUT_N,
    G,
    L,
    n_parts=1,
    mode="accum",
    round_bf16=True,
    BLOCK_M=256,
    BLOCK_N=256,
    num_xcd=8,
    waves_per_eu=2,
    agpr_alloc=0,
    lds_chunk_stride=1152,
    group_m=4,
    xcd_band=32,
    gather_rows=0,
    total_m=0,
):
    """``_compile_grouped_bf16_wgrad`` (untransposed) whose store accumulates into layer ``layer`` of a stacked
    float32 accumulator instead of writing a fresh bf16 gradient; see ``ACC_MODES`` and ``_acc_epilogue``.

    Buffers: A, B, ACC0, ACC1 (ACC1 a placeholder when ``n_parts`` is 1), D (the bf16 output of "final", a
    placeholder otherwise), the two offset tables, ``layer`` (an int32[1] on the device, clamped to [0, L)), and with
    ``gather_rows`` > 0 a ``row_index`` s32[total_m] as for ``_compile_grouped_bf16_wgrad``."""
    if mode not in ACC_MODES:
        raise ValueError(f"mode must be one of {ACC_MODES}, got {mode!r}")
    if n_parts not in (1, 2) or OUT_N % n_parts or (n_parts > 1 and (OUT_N // n_parts) % BLOCK_N):
        raise ValueError(f"n_parts={n_parts} must be 1 or 2 and split OUT_N={OUT_N} at a BLOCK_N={BLOCK_N} multiple")
    if L < 1:
        raise ValueError(f"the accumulator needs at least one layer, got L={L}")
    check_acc_extent(L, G, OUT_M, BLOCK_M)
    N_BLOCKS_M = (OUT_M + BLOCK_M - 1) // BLOCK_M
    N_BLOCKS_N = (OUT_N + BLOCK_N - 1) // BLOCK_N
    TILES_PER_GROUP = N_BLOCKS_M * N_BLOCKS_N
    TOTAL = G * TILES_PER_GROUP
    MASK_M = N_BLOCKS_M * BLOCK_M > OUT_M
    MASK_N = N_BLOCKS_N * BLOCK_N > OUT_N
    SharedStorage = _make_shared_storage(BLOCK_M, BLOCK_N, chunk_stride=lds_chunk_stride)
    GATHER = gather_rows > 0
    if GATHER:
        assert total_m > 0
        check_gather_extent(gather_rows, OUT_M)
    grid = (_grid_x(TOTAL, 0), 1, 1)

    # Shared by the plain and the gathered kernel; not AST-rewritten, so no device control flow of its own.
    def _body(A, B, ACC0, ACC1, D, group_k_offsets, masked_k, layer, row_index, out_m_rt, out_n_rt):
        _ = str(fx.thread_idx.x)
        go_base = fx.Int64(_ptrtoint(_get_iter(group_k_offsets)))
        gk_base = fx.Int64(_ptrtoint(_get_iter(masked_k)))
        ri_base = fx.Int64(_ptrtoint(_get_iter(row_index))) if GATHER else None
        layer_raw = _load_i32(fx.Int64(_ptrtoint(_get_iter(layer))), 0)
        layer_idx = ArithValue(
            arith.select(
                layer_raw < fx.Int32(0),
                fx.Int32(0),
                arith.select(layer_raw > fx.Int32(L - 1), fx.Int32(L - 1), layer_raw),
            ),
            signed=True,
        )
        epilogue = _acc_epilogue(
            (_buffer_ops.extract_base_index(ACC0), _buffer_ops.extract_base_index(ACC1)),
            _buffer_ops.extract_base_index(D),
            layer_idx,
            G=G,
            OUT_M=OUT_M,
            OUT_N=OUT_N,
            n_parts=n_parts,
            mode=mode,
            round_bf16=round_bf16,
            lds_block_m=BLOCK_M // 2,
            lds_block_n=BLOCK_N // 2,
            mask_n=MASK_N,
        )
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        # Dispatch order ranked by a lane-resident descending rank, as in _compile_grouped_bf16_wgrad.
        order_rank = _rank_groups_by_k(gk_base, G)

        def _do_tile(pid):
            tile = xcd_band_remap_pid(pid, TOTAL, num_xcd, xcd_band)
            group_idx = _group_of_slot(order_rank, tile // TILES_PER_GROUP)
            local_tile = tile % TILES_PER_GROUP
            block_m, block_n = group_m_tile_decode(local_tile, N_BLOCKS_M, N_BLOCKS_N, group_m)
            m_start = _load_i64_as_i32(go_base, group_idx)
            m_end = m_start + _load_i64_as_i32(gk_base, group_idx)
            grouped_gemm_bf16_variable_k_tile(
                A,
                B,
                None,
                group_idx,
                block_m,
                block_n,
                m_start,
                m_end,
                lds,
                out_m_rt,
                out_n_rt,
                G=G,
                OUT_M=OUT_M,
                OUT_N=OUT_N,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                lds_chunk_stride=lds_chunk_stride,
                mask_m=MASK_M,
                gather_index=ri_base,
                gather_rows=gather_rows,
                total_m=total_m,
                epilogue=epilogue,
            )

        _do_tile(fx.block_idx.x)

    attrs = (waves_per_eu, agpr_alloc, "512,512")

    if GATHER:

        @flyc.kernel(known_block_size=[512, 1, 1])
        def kernel_grouped_variable_k_acc_gather(
            A: fx.Tensor,
            B: fx.Tensor,
            ACC0: fx.Tensor,
            ACC1: fx.Tensor,
            D: fx.Tensor,
            group_k_offsets: fx.Tensor,
            masked_k: fx.Tensor,
            layer: fx.Tensor,
            row_index: fx.Tensor,
            out_m_rt: fx.Int32,
            out_n_rt: fx.Int32,
        ):
            _body(A, B, ACC0, ACC1, D, group_k_offsets, masked_k, layer, row_index, out_m_rt, out_n_rt)

        @flyc.jit
        def launch_grouped_variable_k_acc_gather(
            A: fx.Tensor,
            B: fx.Tensor,
            ACC0: fx.Tensor,
            ACC1: fx.Tensor,
            D: fx.Tensor,
            group_k_offsets: fx.Tensor,
            masked_k: fx.Tensor,
            layer: fx.Tensor,
            row_index: fx.Tensor,
            out_m_rt: fx.Int32,
            out_n_rt: fx.Int32,
            stream: fx.Stream,
        ):
            kernel_grouped_variable_k_acc_gather(
                A, B, ACC0, ACC1, D, group_k_offsets, masked_k, layer, row_index, out_m_rt, out_n_rt,
                value_attrs=make_value_attrs(*attrs),
            ).launch(grid=grid, block=(512, 1, 1), stream=stream)

        return launch_grouped_variable_k_acc_gather

    @flyc.kernel(known_block_size=[512, 1, 1])
    def kernel_grouped_variable_k_acc(
        A: fx.Tensor,
        B: fx.Tensor,
        ACC0: fx.Tensor,
        ACC1: fx.Tensor,
        D: fx.Tensor,
        group_k_offsets: fx.Tensor,
        masked_k: fx.Tensor,
        layer: fx.Tensor,
        out_m_rt: fx.Int32,
        out_n_rt: fx.Int32,
    ):
        _body(A, B, ACC0, ACC1, D, group_k_offsets, masked_k, layer, None, out_m_rt, out_n_rt)

    @flyc.jit
    def launch_grouped_variable_k_acc(
        A: fx.Tensor,
        B: fx.Tensor,
        ACC0: fx.Tensor,
        ACC1: fx.Tensor,
        D: fx.Tensor,
        group_k_offsets: fx.Tensor,
        masked_k: fx.Tensor,
        layer: fx.Tensor,
        out_m_rt: fx.Int32,
        out_n_rt: fx.Int32,
        stream: fx.Stream,
    ):
        kernel_grouped_variable_k_acc(
            A, B, ACC0, ACC1, D, group_k_offsets, masked_k, layer, out_m_rt, out_n_rt,
            value_attrs=make_value_attrs(*attrs),
        ).launch(grid=grid, block=(512, 1, 1), stream=stream)

    return launch_grouped_variable_k_acc


@functools.lru_cache(maxsize=64)
def _compile_grouped_bf16_nt(
    M_TILES,
    N,
    K,
    G,
    BLOCK_M=256,
    BLOCK_N=256,
    GROUP_M=1,
    num_xcd=8,
    xcd_band=32,
    waves_per_eu=2,
    agpr_alloc=0,
    nt_vmcnt=3,
    ab_ty=fx.BFloat16,
    out_fp16=False,
    cap_cu=0,
):
    check_nt_vmcnt(nt_vmcnt)
    # cap_cu > 0 reserves CUs for a co-running kernel: a fixed grid of cap_cu WGs strides the
    # tile space instead of one WG per tile. cap_cu = 0 keeps the one-tile-per-WG launch the
    # full-device path was tuned on, byte for byte.
    persistent = cap_cu > 0
    # Tiles are cut per expert (build_m_tile_table), so none straddles two whatever the lengths.
    N_BLOCKS_M = M_TILES
    N_BLOCKS_N = (N + BLOCK_N - 1) // BLOCK_N
    TOTAL_TILES = N_BLOCKS_M * N_BLOCKS_N
    B_GRP = N * K  # elements of one expert's weight slab
    assert GROUP_M >= 1 and GROUP_M & (GROUP_M - 1) == 0, "GROUP_M must be a power of two"
    SharedStorage = _make_shared_storage(BLOCK_M, BLOCK_N)

    @flyc.kernel(known_block_size=[512, 1, 1])
    def kernel_grouped_nt(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        m_tiles: fx.Tensor,
        c_n: fx.Int32,
    ):
        _ = str(fx.thread_idx.x)
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        mt_base = fx.Int64(_ptrtoint(_get_iter(m_tiles)))

        # Free function, not inlined at the call: the ast-rewriter would otherwise collect the
        # loaders built inside it as scf.for iter_args. Same reason as the fp8 kernel's _do_tile.
        def _do_tile(pid):
            tile = xcd_band_remap_pid(pid, TOTAL_TILES, num_xcd, xcd_band)
            block_m, block_n = group_m_tile_decode(tile, N_BLOCKS_M, N_BLOCKS_N, GROUP_M)
            _e = block_m * fx.Int32(3)
            g_idx = _load_i32(mt_base, _e)
            m_row = _load_i32(mt_base, _e + fx.Int32(1))
            # Wave-uniform: these three feed SRD bases and record counts, and a buffer descriptor
            # built from a per-lane value is garbage -- which is how the row count first showed up,
            # as a non-deterministic wrong answer rather than a fault.
            m_rows = _readfirstlane_i32(_load_i32(mt_base, _e + fx.Int32(2)))

            a_base = fx.Int64(_ptrtoint(_get_iter(A)))
            b_base = fx.Int64(_ptrtoint(_get_iter(B)))
            c_base = fx.Int64(_ptrtoint(_get_iter(C)))
            # Sized by the tile's own rows: the last tile of a run is short, and a fixed BLOCK_M
            # window would read past the end of A for the final expert.
            a_tile = make_bf16_fp16_tile_tensor(a_base, _i64(m_row) * fx.Int64(K * 2), m_rows * fx.Int32(K))
            b_tile = make_bf16_fp16_tile_tensor(b_base, _i64(g_idx) * fx.Int64(B_GRP * 2), B_GRP)
            c_tile = make_bf16_fp16_tile_tensor(
                c_base, _i64(m_row) * fx.Int64(2) * _i64(c_n), m_rows * fx.Int32(N)
            )

            gemm_bf16_nt_tile(
                a_tile,
                b_tile,
                c_tile,
                m_rows,  # a short run ends in a tile that stores fewer than BLOCK_M rows
                c_n,
                lds,
                fx.Int32(0),  # A/C are already rebased onto this tile's rows
                block_n,
                K=K,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                n_blocks=N_BLOCKS_N,
                GROUP_M=GROUP_M,
                num_xcd=num_xcd,
                ab_ty=ab_ty,
                out_fp16=out_fp16,
                nt_vmcnt=nt_vmcnt,
                pair_n=N % 2 == 0 and not out_fp16,
                n_tail=N % BLOCK_N,
                persistent=persistent,
            )

        if const_expr(persistent):
            for t in range(fx.block_idx.x, TOTAL_TILES, fx.grid_dim.x):
                _do_tile(t)
        else:
            _do_tile(fx.block_idx.x)

    @flyc.jit
    def launch_grouped_nt(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        m_tiles: fx.Tensor,
        c_n: fx.Int32,
        stream: fx.Stream,
    ):
        kernel_grouped_nt(
            A,
            B,
            C,
            m_tiles,
            c_n,
            value_attrs=make_value_attrs(waves_per_eu, agpr_alloc, "512,512"),
        ).launch(grid=(_grid_x(TOTAL_TILES, cap_cu), 1, 1), block=(512, 1, 1), stream=stream)

    return launch_grouped_nt


@functools.lru_cache(maxsize=64)
def _compile_grouped_bf16_nn(
    M_TILES,
    N,
    K,
    G,
    BLOCK_M=256,
    BLOCK_N=256,
    GROUP_M=1,
    num_xcd=8,
    xcd_band=32,
    waves_per_eu=2,
    agpr_alloc=0,
    nt_vmcnt=3,
    ab_ty=fx.BFloat16,
    out_fp16=False,
    cap_cu=0,
    gather_rows=0,
    total_m=0,
):
    """``gather_rows`` > 0 compiles the gathered-A variant: the launcher takes an extra ``row_index`` s32[total_m]
    after ``m_tiles``, ``A`` is the ``[gather_rows, K]`` source, and output row ``r`` multiplies source row
    ``row_index[r]`` (zeros for an index outside ``[0, gather_rows)``)."""
    check_nt_vmcnt(nt_vmcnt)
    # See _compile_grouped_bf16_nt: cap_cu = 0 keeps the tuned one-tile-per-WG launch.
    persistent = cap_cu > 0
    N_BLOCKS_M = M_TILES
    N_BLOCKS_N = (N + BLOCK_N - 1) // BLOCK_N
    TOTAL_TILES = N_BLOCKS_M * N_BLOCKS_N
    B_GRP = N * K  # elements of one expert's weight slab
    SharedStorage = _make_shared_storage(BLOCK_M, BLOCK_N)
    GATHER = gather_rows > 0
    if GATHER:
        assert total_m > 0
        check_gather_extent(gather_rows, K)

    # _grid_x rejects cap_cu > 0, so every launch is one tile per WG. _body is shared by the plain and the
    # gathered kernel and is not AST-rewritten, so it holds no device control flow of its own.
    grid = (_grid_x(TOTAL_TILES, cap_cu), 1, 1)

    def _body(A, B, C, m_tiles, row_index, c_n):
        _ = str(fx.thread_idx.x)
        mt_base = fx.Int64(_ptrtoint(_get_iter(m_tiles)))
        ri_base = fx.Int64(_ptrtoint(_get_iter(row_index))) if GATHER else None
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()

        # Free function for the same ast-rewriter reason as the NT kernel.
        def _do_tile(pid):
            tile = xcd_band_remap_pid(pid, TOTAL_TILES, num_xcd, xcd_band)
            block_m, block_n = group_m_tile_decode(tile, N_BLOCKS_M, N_BLOCKS_N, GROUP_M)
            _e = block_m * fx.Int32(3)
            g_idx = _load_i32(mt_base, _e)
            m_row = _load_i32(mt_base, _e + fx.Int32(1))
            # Wave-uniform: these three feed SRD bases and record counts, and a buffer descriptor
            # built from a per-lane value is garbage -- which is how the row count first showed up,
            # as a non-deterministic wrong answer rather than a fault.
            m_rows = _readfirstlane_i32(_load_i32(mt_base, _e + fx.Int32(2)))

            a_base = fx.Int64(_ptrtoint(_get_iter(A)))
            b_base = fx.Int64(_ptrtoint(_get_iter(B)))
            c_base = fx.Int64(_ptrtoint(_get_iter(C)))
            a_gather = None
            if const_expr(GATHER):
                # The whole source, bounded by its own rows: a gathered row can be any of them.
                a_tile = make_bf16_fp16_tile_tensor(a_base, fx.Int64(0), fx.Int32(gather_rows * K))
                a_gather = _gather_row_offset(ri_base, m_row, m_rows, total_m, gather_rows, K)
            else:
                # Sized by the tile's own rows: the last tile of a run is short, and a fixed BLOCK_M
                # window would read past the end of A for the final expert.
                a_tile = make_bf16_fp16_tile_tensor(a_base, _i64(m_row) * fx.Int64(K * 2), m_rows * fx.Int32(K))
            b_tile = make_bf16_fp16_tile_tensor(b_base, _i64(g_idx) * fx.Int64(B_GRP * 2), B_GRP)
            c_tile = make_bf16_fp16_tile_tensor(
                c_base, _i64(m_row) * fx.Int64(2) * _i64(c_n), m_rows * fx.Int32(N)
            )

            gemm_bf16_nn_tile(
                a_tile,
                b_tile,
                c_tile,
                m_rows,  # a short run ends in a tile that stores fewer than BLOCK_M rows
                c_n,
                lds,
                fx.Int32(0),  # A/C are already rebased onto this tile's rows
                block_n,
                K=K,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                n_blocks=N_BLOCKS_N,
                GROUP_M=GROUP_M,
                num_xcd=num_xcd,
                ab_ty=ab_ty,
                out_fp16=out_fp16,
                nt_vmcnt=nt_vmcnt,
                n_tail=N % BLOCK_N,
                persistent=persistent,
                a_gather=a_gather,
            )

        _do_tile(fx.block_idx.x)

    if GATHER:

        @flyc.kernel(known_block_size=[512, 1, 1])
        def kernel_grouped_nn_gather(
            A: fx.Tensor,
            B: fx.Tensor,
            C: fx.Tensor,
            m_tiles: fx.Tensor,
            row_index: fx.Tensor,
            c_n: fx.Int32,
        ):
            _body(A, B, C, m_tiles, row_index, c_n)

        @flyc.jit
        def launch_grouped_nn_gather(
            A: fx.Tensor,
            B: fx.Tensor,
            C: fx.Tensor,
            m_tiles: fx.Tensor,
            row_index: fx.Tensor,
            c_n: fx.Int32,
            stream: fx.Stream,
        ):
            attrs = make_value_attrs(waves_per_eu, agpr_alloc, "512,512")
            kernel_grouped_nn_gather(A, B, C, m_tiles, row_index, c_n, value_attrs=attrs).launch(
                grid=grid, block=(512, 1, 1), stream=stream
            )

        return launch_grouped_nn_gather

    @flyc.kernel(known_block_size=[512, 1, 1])
    def kernel_grouped_nn(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        m_tiles: fx.Tensor,
        c_n: fx.Int32,
    ):
        _body(A, B, C, m_tiles, None, c_n)

    @flyc.jit
    def launch_grouped_nn(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        m_tiles: fx.Tensor,
        c_n: fx.Int32,
        stream: fx.Stream,
    ):
        kernel_grouped_nn(
            A,
            B,
            C,
            m_tiles,
            c_n,
            value_attrs=make_value_attrs(waves_per_eu, agpr_alloc, "512,512"),
        ).launch(grid=grid, block=(512, 1, 1), stream=stream)

    return launch_grouped_nn


@functools.lru_cache(maxsize=64)
def _compile_grouped_bf16_scatter(
    layout,
    M_TILES,
    N,
    K,
    G,
    Q,
    has_scale,
    store_c,
    BLOCK_M=256,
    BLOCK_N=256,
    GROUP_M=1,
    num_xcd=8,
    xcd_band=32,
    waves_per_eu=2,
):
    """The grouped ``layout`` ("nn" or "nt") GEMM with the row-scatter epilogue of ``scatter_epilogue``: rows with
    ``dst_row[r]`` in ``[0, Q)`` also go to ``dst[dst_row[r]]`` [Q, N], scaled by ``row_scale[r]`` when
    ``has_scale``. ``store_c`` picks the rows of C still stored. Same tiling and schedule as
    ``_compile_grouped_bf16_nn`` / ``_nt`` (one tile per WG). N must be a BLOCK_N multiple, so every tile takes the
    main wave grid the epilogue's row mapping assumes."""
    from jax_flydsl.kernels.grouped_gemm.scatter_epilogue import ScatterRowsStoreBf16

    if layout not in ("nn", "nt"):
        raise ValueError(f"layout must be 'nn' or 'nt', got {layout!r}")
    if BLOCK_M != 256 or BLOCK_N != 256:
        raise ValueError(f"the scatter epilogue needs 256x256 tiles, got {BLOCK_M}x{BLOCK_N}")
    if N % BLOCK_N:
        raise ValueError(f"the scatter epilogue needs N % {BLOCK_N} == 0, got N={N}")
    agpr_alloc, nt_vmcnt = 0, 3
    check_nt_vmcnt(nt_vmcnt)
    tile_fn = gemm_bf16_nn_tile if layout == "nn" else gemm_bf16_nt_tile
    N_BLOCKS_M = M_TILES
    N_BLOCKS_N = N // BLOCK_N
    TOTAL_TILES = N_BLOCKS_M * N_BLOCKS_N
    B_GRP = N * K
    SharedStorage = _make_shared_storage(BLOCK_M, BLOCK_N)
    # N % 256 == 0 makes N even, so the NT tile always takes its paired-column store.
    extra = {"pair_n": True} if layout == "nt" else {}
    grid = (_grid_x(TOTAL_TILES, 0), 1, 1)

    def _body(A, B, C, m_tiles, dst_row, row_scale, dst, c_n):
        _ = str(fx.thread_idx.x)
        mt_base = fx.Int64(_ptrtoint(_get_iter(m_tiles)))
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()

        # Free function for the same ast-rewriter reason as the NT kernel.
        def _do_tile(pid):
            tile = xcd_band_remap_pid(pid, TOTAL_TILES, num_xcd, xcd_band)
            block_m, block_n = group_m_tile_decode(tile, N_BLOCKS_M, N_BLOCKS_N, GROUP_M)
            _e = block_m * fx.Int32(3)
            g_idx = _load_i32(mt_base, _e)
            m_row = _load_i32(mt_base, _e + fx.Int32(1))
            m_rows = _readfirstlane_i32(_load_i32(mt_base, _e + fx.Int32(2)))

            a_base = fx.Int64(_ptrtoint(_get_iter(A)))
            b_base = fx.Int64(_ptrtoint(_get_iter(B)))
            c_base = fx.Int64(_ptrtoint(_get_iter(C)))
            a_tile = make_bf16_fp16_tile_tensor(a_base, _i64(m_row) * fx.Int64(K * 2), m_rows * fx.Int32(K))
            b_tile = make_bf16_fp16_tile_tensor(b_base, _i64(g_idx) * fx.Int64(B_GRP * 2), B_GRP)
            c_tile = make_bf16_fp16_tile_tensor(c_base, _i64(m_row) * fx.Int64(N * 2), m_rows * fx.Int32(N))
            row_off = _i64(m_row) * fx.Int64(4)
            index_addr = fx.Int64(_ptrtoint(_get_iter(dst_row))) + row_off
            scale_addr = fx.Int64(_ptrtoint(_get_iter(row_scale))) + row_off if has_scale else None
            dst_addr = fx.Int64(_ptrtoint(_get_iter(dst)))

            def store_factory(C_, c_m, c_n_, out_ty, cache_modifier=0):
                # Static N: the launch always passes c_n == N, and the scatter offsets need it at trace time.
                return ScatterRowsStoreBf16(
                    C_,
                    c_m,
                    N,
                    out_ty,
                    cache_modifier,
                    dst_addr=dst_addr,
                    n_dst_rows=Q,
                    index_addr=index_addr,
                    scale_addr=scale_addr,
                    half_rows=BLOCK_M // 2,
                    store_c=store_c,
                )

            tile_fn(
                a_tile,
                b_tile,
                c_tile,
                m_rows,
                c_n,
                lds,
                fx.Int32(0),
                block_n,
                K=K,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                n_blocks=N_BLOCKS_N,
                GROUP_M=GROUP_M,
                num_xcd=num_xcd,
                nt_vmcnt=nt_vmcnt,
                n_tail=0,
                store_factory=store_factory,
                **extra,
            )

        _do_tile(fx.block_idx.x)

    if layout == "nn":

        @flyc.kernel(known_block_size=[512, 1, 1])
        def kernel_grouped_nn_scatter(
            A: fx.Tensor,
            B: fx.Tensor,
            C: fx.Tensor,
            m_tiles: fx.Tensor,
            dst_row: fx.Tensor,
            row_scale: fx.Tensor,
            dst: fx.Tensor,
            c_n: fx.Int32,
        ):
            _body(A, B, C, m_tiles, dst_row, row_scale, dst, c_n)

        @flyc.jit
        def launch_grouped_nn_scatter(
            A: fx.Tensor,
            B: fx.Tensor,
            C: fx.Tensor,
            m_tiles: fx.Tensor,
            dst_row: fx.Tensor,
            row_scale: fx.Tensor,
            dst: fx.Tensor,
            c_n: fx.Int32,
            stream: fx.Stream,
        ):
            attrs = make_value_attrs(waves_per_eu, agpr_alloc, "512,512")
            kernel_grouped_nn_scatter(A, B, C, m_tiles, dst_row, row_scale, dst, c_n, value_attrs=attrs).launch(
                grid=grid, block=(512, 1, 1), stream=stream
            )

        return launch_grouped_nn_scatter

    @flyc.kernel(known_block_size=[512, 1, 1])
    def kernel_grouped_nt_scatter(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        m_tiles: fx.Tensor,
        dst_row: fx.Tensor,
        row_scale: fx.Tensor,
        dst: fx.Tensor,
        c_n: fx.Int32,
    ):
        _body(A, B, C, m_tiles, dst_row, row_scale, dst, c_n)

    @flyc.jit
    def launch_grouped_nt_scatter(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        m_tiles: fx.Tensor,
        dst_row: fx.Tensor,
        row_scale: fx.Tensor,
        dst: fx.Tensor,
        c_n: fx.Int32,
        stream: fx.Stream,
    ):
        attrs = make_value_attrs(waves_per_eu, agpr_alloc, "512,512")
        kernel_grouped_nt_scatter(A, B, C, m_tiles, dst_row, row_scale, dst, c_n, value_attrs=attrs).launch(
            grid=grid, block=(512, 1, 1), stream=stream
        )

    return launch_grouped_nt_scatter
