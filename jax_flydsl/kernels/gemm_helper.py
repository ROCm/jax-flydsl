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
#
# Forked into jax-flydsl from AMD-AGI/Primus-Turbo
# (primus_turbo/flydsl/utils/gemm_helper.py) at ff4898e.
#
# Code no jax-flydsl op uses is removed.
# Local changes: imports point at jax_flydsl.kernels; the torch-only host
# helpers (resolve_accum_out, compile_with_scratch_out, current_stream,
# _robust_time, _robust_ab_ratio) and the torch import are dropped; and
# StoreCPerTensor gains store_swiglu, the GLU epilogue store.
###############################################################################

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import fly as fly_dialect
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects.fly_rocdl import TargetAddressSpace
from flydsl.compiler.ast_rewriter import (
    InsertEmptyYieldForSCFFor,
    ReplaceIfWithDispatch,
)
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.arith import _to_raw as _raw
from flydsl.expr.typing import AddressSpace, PointerType, T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import ArithValue

from jax_flydsl.kernels import buffer_ops as _buffer_ops
from jax_flydsl.kernels.buffer_ops import buffer_store, create_buffer_resource
from jax_flydsl.kernels.prims import (
    _as_index,
    _lds_barrier,
    _lds_ptr_from_i32,
    _readfirstlane_i32,
    _readlane_i32,
    _res_of,
    ceildiv,
    floordiv_pow2,
)


_PRESHUF_KT = 16  # scale-preshuffle k-tile (rows*KT dwords staged in LDS per workgroup)


def scale_opsel(k, pack=1):
    return k % pack


def make_fp8_buffer_tensor_rebased(arg_i8, fp8_ir_t, base_elems, num_records_bytes):
    """Build an fp8 BufferDesc tensor with the SRD base advanced by ``base_elems`` (fp8/int8
    = 1 byte/elem), in 64-bit. Folds a per-tile huge element offset into the
    descriptor base so the buffer voffset/soffset stay small int32 -> addresses
    inputs > 2^31 elems / > 4GB that the flat-shape pack and 32-bit voffset cannot.
    ``num_records_bytes`` bounds the SRD from the shifted base (HW OOB clamp)."""
    base = arith.index_cast(T.i64, _buffer_ops.extract_base_index(arg_i8))
    # Pin the wave-uniform shifted base + num_records to SGPRs: the group-scan base reads
    # as VGPR -> VGPR SRD -> readfirstlane waterfall per K-loop load. Pin keeps it scalar.
    base = _readfirstlane_i32(base + arith.index_cast(T.i64, base_elems))
    nr = arith.minui(arith.index_cast(T.index, num_records_bytes), arith.index(0xFFFFFFFF))
    nrec = fx.Int64(_readfirstlane_i32(arith.index_cast(T.i64, nr)))
    # global int8 ptr at the shifted addr -> int8 BufferDesc fat ptr -> recast fp8.
    base_ptr = fx.inttoptr(fx.PointerType.get(elem_ty=T.i8, address_space=1, alignment=16), base)
    buf_ptr = fx.rocdl.make_buffer_ptr(base_ptr, num_records_bytes=nrec)
    lay = fx.make_layout(0x40000000, 1)  # 1D flat; HW bounds via num_records
    iter_i8 = fx.get_iter(fx.make_view(buf_ptr, lay))
    f8_buf_ptr_ty = fx.PointerType.get(
        elem_ty=fp8_ir_t,
        address_space=TargetAddressSpace.BufferDesc,
        alignment=fx.PointerType(iter_i8.type).alignment,
    )
    iter_f8 = fx.recast_iter(f8_buf_ptr_ty, iter_i8)
    return fx.Tensor(fx.make_view(iter_f8, lay))


def make_bf16_buffer_tensor_rebased(arg, bf16_ir_t, base_bytes, num_records_bytes):
    """make_fp8_buffer_tensor_rebased for a 2-byte (bf16/fp16) operand: SRD base
    advanced by ``base_bytes`` (i64), bounded by ``num_records_bytes`` (HW OOB clamp
    -> per-group K-tail reads 0). Folds the per-group token base into the descriptor
    so the buffer voffset/soffset stay int32 even past 2^31 elems."""
    base = arith.index_cast(T.i64, _buffer_ops.extract_base_index(arg))
    base_off = arith.index_cast(T.i64, arith.index_cast(T.index, base_bytes))
    base = _readfirstlane_i32(base + base_off)
    nr = arith.minui(arith.index_cast(T.index, num_records_bytes), arith.index(0xFFFFFFFF))
    nrec = fx.Int64(_readfirstlane_i32(arith.index_cast(T.i64, nr)))
    base_ptr = fx.inttoptr(fx.PointerType.get(elem_ty=T.i8, address_space=1, alignment=16), base)
    buf_ptr = fx.rocdl.make_buffer_ptr(base_ptr, num_records_bytes=nrec)
    lay = fx.make_layout(0x40000000, 1)
    iter_i8 = fx.get_iter(fx.make_view(buf_ptr, lay))
    bf_buf_ptr_ty = fx.PointerType.get(
        elem_ty=bf16_ir_t,
        address_space=TargetAddressSpace.BufferDesc,
        alignment=fx.PointerType(iter_i8.type).alignment,
    )
    iter_bf = fx.recast_iter(bf_buf_ptr_ty, iter_i8)
    return fx.Tensor(fx.make_view(iter_bf, lay))


def make_bf16_fp16_tile_tensor(base_i64, byte_offset, elems):
    """Per-tile 2-byte (bf16/fp16) global view with base rebased by ``byte_offset`` in
    int64 (keeps per-lane voffset int32 past a >4GB pool). Returns a plain global view;
    the caller feeds it straight to gemm_tile, so the nt_tile API stays unchanged."""
    ptr_ty = PointerType.get(elem_ty=fx.BFloat16.ir_type, address_space=AddressSpace.Global, alignment=16)
    # A VMEM-loaded base reads as divergent even though it is wave-uniform, which would wrap every `buffer_load ... lds` in a per-lane waterfall.
    tile_ptr = fx.inttoptr(ptr_ty, _readfirstlane_i32(base_i64 + byte_offset))
    return fx.make_view(tile_ptr, fx.make_layout(elems, 1))


def lds_row_swizzle(row, chunks):
    """XOR key, in 16B chunks, for a `chunks`-wide LDS row: it spreads the 16B column one
    ds_read_b64_tr_b8 gathers across the gfx950 LDS banks. Shared by the g2s write side
    (swizzle_128) and the transpose read side (S2RLoaderTr._ptr_off) so the two cannot drift."""
    return ((row % 16) // 2) & (chunks - 1)


def swizzle_128(row, col, width=128):
    """XOR bank-swizzle over a `width`=2**k logical row (width=128 is byte-identical to the
    original fixed-128 form). The key only permutes the width//16 chunks inside one row, so
    the row index passes through unchanged."""
    return row, col ^ (lds_row_swizzle(row, width // 16) * 16)


def compute_global_swizzle(lane_id, wave_id, K, n_rounds, preshuffled):
    offsets = []
    n_waves = fx.block_dim.x // 64
    for round in range_constexpr(n_rounds):
        if const_expr(preshuffled):
            row = lane_id % 8 + wave_id * 8 + round * (n_waves * 8)
            col = (lane_id // 8) * 16
            offsets.append(
                (row // 16) * (K * 16)
                + (row % 16) * 16
                + (col // 64) * 1024
                + ((col % 64) // 16) * 256
                + (col % 16)
            )
        else:
            row = lane_id // 8 + wave_id * 8 + round * (n_waves * 8)
            col = (lane_id % 8) * 16
            r, c = swizzle_128(row, col)
            offsets.append(r * K + c)
    return offsets


def g2s_lds_imm(step, lds_step, n_grp=0):
    """Part of a wave-major g2s step's LDS offset that fits the buffer instruction's 12-bit
    immediate; the rest still has to go through M0.  ``n_grp`` is how many steps share one M0
    write, defaulting to the whole 4096-byte immediate window -- a stream whose source rows
    cannot pay for that window takes a narrower one.  ``lds_step`` 0 marks the legacy
    step-major fill, where every step needs its own M0 write."""
    if not lds_step:
        return 0
    return (step % (n_grp or (4096 // lds_step))) * lds_step


class G2SLoader:
    def __init__(
        self,
        gl_src,
        gl_offsets,
        n_load_steps,
        lds_dtype,
        wave_id,
        chunk_stride=1024,
        rebase=None,
        wm_win=0,
        lds_step=0,
        lds_grp=0,
    ):
        self.g2lds_atom = fx.make_copy_atom(fx.rocdl.BufferCopyLDS128b(), 128)
        self.LdsPtr_t = fx.PointerType.get(lds_dtype, 2, 512)
        self.gl_src = gl_src
        self.gl_offsets = gl_offsets
        self.n_load_steps = n_load_steps
        self.wave_id = wave_id
        self.n_waves = fx.block_dim.x // 64
        # Padding the per-wave chunk stride moves a transposed read's four lane groups off one bank half; reader and LDS pool must agree.
        self.chunk_stride = chunk_stride
        # Wave-major mode (steps per M0 window, 0 = step-major). The wave's chunks are
        # contiguous and ``gl_offsets`` carries the asm's 12-bit immediate pre-subtracted,
        # which this copy has no field for and so adds back.
        self.wm_win = wm_win
        # i64-traversal mode. None -> the K-offset rides the 32-bit soffset (caps the operand
        # span at < 2^32 fp8). A (arg_i8, fp8_ir_t, base_elems, num_records_bytes) tuple re-bases
        # the SRD per load instead (k_offset folds into the i64 base), lifting the cap.
        self.rebase = rebase
        # Wave-major fill: this wave's chunks sit ``lds_step`` apart instead of one whole-WG
        # step apart. ``gl_offsets`` arrives with that immediate already taken out; this path
        # emits no immediate, so it puts it back on the soffset. ``lds_grp`` is the stream's
        # M0 window in steps and must match the one ``gl_offsets`` was built with.
        self.lds_step = lds_step
        self.lds_grp = lds_grp
        assert not (wm_win and lds_step), "wm_win and lds_step each restore the same immediate"

    def _src_div(self, k_offset):
        """(divided source tensor, soffset) for one load. int32 path returns the
        prebuilt source and rides k_offset on soffset; i64 path folds k_offset
        into the SRD base and returns soffset 0."""
        if self.rebase is None:
            return self.gl_src, k_offset
        arg_i8, fp8_t, base_elems, nrec = self.rebase
        off = _as_index(k_offset)
        # Clamp the shifted num_records to >= 0: an over-launched/masked tile (grouped
        # over-launch guard) can produce off > nrec; a signed-negative remainder would
        # wrap to a huge unsigned SRD bound (minui in make_fp8_buffer_tensor_rebased)
        # and read out of bounds. 0 records -> HW drops every load (matches int32 masking).
        rem = arith.maxsi(_as_index(nrec) - off, arith.index(0))
        g = make_fp8_buffer_tensor_rebased(arg_i8, fp8_t, _as_index(base_elems) + off, rem)
        return fx.logical_divide(g, fx.make_layout(1, 1)), 0

    def _lds_dst_at(self, lds_dst, step, base_off=None):
        cs = self.chunk_stride
        # Two wave-major fills share this layout: the grouped kernel's (``wm_win``, which
        # puts the pre-subtracted immediate back on the voffset) and the dense kernel's
        # (``lds_step``, which puts it back on the soffset). A loader uses one or neither.
        if self.wm_win or self.lds_step:
            step_off = self.wave_id * (self.n_load_steps * cs) + step * cs
        else:
            step_off = self.wave_id * cs + step * (self.n_waves * cs)
        base_i32 = fx.Int32(fx.ptrtoint(lds_dst.ptr))
        if base_off is not None:  # runtime LDS-stage byte offset (double-buffer parity)
            base_i32 = base_i32 + base_off
        sum_i32 = base_i32 + fx.Int32(step_off)
        lds_ptr = fx.inttoptr(self.LdsPtr_t, sum_i32)
        return fx.make_view(lds_ptr, fx.make_layout(1, 1))

    def load(self, lds_dst, k_offset, base_off=None):
        src_div, soff = self._src_div(k_offset)
        for step in range_constexpr(self.n_load_steps):
            off = fx.Int32(self.gl_offsets[step])
            if self.wm_win:
                off = off + (step % self.wm_win) * self.chunk_stride
            src = fx.slice(src_div, (None, off))
            dst = self._lds_dst_at(lds_dst, step, base_off)
            imm = g2s_lds_imm(step, self.lds_step, self.lds_grp)
            so = fx.Int32(soff) + fx.Int32(imm) if imm else fx.Int32(soff)
            fx.copy(self.g2lds_atom, src, dst, soffset=so)


def pack_i32x4_i32x8(lo, hi):
    # Pack two i32x4 as one i32x8
    return lo.shuffle(hi, list(range(8)))


class _S2RLoaderBase:
    """Shared ctor for LDS->register operand loaders: caches the per-lane id,
    this wave's tile index, and the tile count."""

    def __init__(self, wave_idx, n_tiles):
        self.lane_id = fx.thread_idx.x % 64
        self.wave_idx = wave_idx
        self.n_tiles = n_tiles


class S2RLoader(_S2RLoaderBase):
    def _vec_load_16xf8(self, lds_src, offset):
        off_tup = fx.make_int_tuple(offset)
        ptr_off = fx.add_offset(lds_src.ptr, off_tup)
        i8_iter = fx.recast_iter(fx.Uint8, ptr_off)
        view = fx.make_view(i8_iter, fx.make_layout(16, 1))
        return view.load()

    def load(self, lds_src, preshuffled=False):
        frag = []
        for i in range_constexpr(self.n_tiles):
            halves = []
            row = self.wave_idx * (self.n_tiles * 16) + i * 16 + self.lane_id % 16
            for step in range_constexpr(2):
                col = (self.lane_id // 16) * 16 + step * 64
                if const_expr(preshuffled):
                    offset = (row // 8) * 1024 + (row % 8) * 16 + (col // 16) * 128
                else:
                    row_swz, col_swz = swizzle_128(row, col)
                    offset = row_swz * 128 + col_swz
                v = self._vec_load_16xf8(lds_src, offset)
                halves.append(v.bitcast(fx.Int32))
            frag.append(pack_i32x4_i32x8(halves[0], halves[1]))
        return frag

    def base_addr(self, lds_src, preshuffled=False):
        """Per-lane LDS byte address pairs for the bare-asm whole-loop: mirrors `load()`'s
        addressing but returns addresses so `ds_line` can emit 2x ds_read_b128 (no HW
        transpose) for an already-M/N-major operand. Same [[p0,p1]]*n_tiles shape as
        `S2RLoaderTr.base_addr` (interchangeable); p0/p1 are the two 16B halves of one
        32-elem fragment, not two lane-group bases."""
        base = fx.Int32(fx.ptrtoint(lds_src.ptr))
        out = []
        for i in range_constexpr(self.n_tiles):
            row = self.wave_idx * (self.n_tiles * 16) + i * 16 + self.lane_id % 16
            addrs = []
            for step in range_constexpr(2):
                col = (self.lane_id // 16) * 16 + step * 64
                if const_expr(preshuffled):
                    offset = (row // 8) * 1024 + (row % 8) * 16 + (col // 16) * 128
                else:
                    row_swz, col_swz = swizzle_128(row, col)
                    offset = row_swz * 128 + col_swz
                addrs.append(base + fx.Int32(offset))
            out.append(addrs)
        return out


def wait_barrier(count):
    _llvm.inline_asm(
        res=None,
        operands_=[],
        asm_string=f"s_waitcnt vmcnt({count})\ns_barrier",
        constraints="",
        has_side_effects=True,
    )


# ── MXFP8 scaled MFMA + per-1x32 E8M0 scale loaders (block-scaled dense GEMM);
#    scales are pre-shuffled by the quant / FlyDSL preshuffle.


def _asm_mma_scale_do(a, b, c, sa, sb, opsel, cbsz=0, blgp=0):
    """Inline-asm scaled MFMA v_mfma_scale_f32_16x16x128_f8f6f4. =&v early-clobber
    forces dst disjoint from srcA/srcB; opaque to the backend so it co-schedules with
    the asm ds_read_b64_tr_b8 loads. opsel (0..3) picks the packed E8M0 byte via
    op_sel (low bit) / op_sel_hi (high bit). cbsz/blgp select srcA/srcB fp8 format
    (0=E4M3, 1=E5M2)."""
    v4f32 = ir.VectorType.get([4], ir.F32Type.get())
    lo = opsel & 1
    hi = (opsel >> 1) & 1
    osel = f"op_sel:[{lo},{lo},0] op_sel_hi:[{hi},{hi},0]"
    cons = "=&v,v,v,0,v,v"  # VGPR early-clobber accumulator
    op = _llvm.InlineAsmOp(
        res=v4f32,
        operands_=[_raw(a), _raw(b), _raw(c), _raw(sa), _raw(sb)],
        asm_string=f"v_mfma_scale_f32_16x16x128_f8f6f4 $0, $1, $2, $0, $4, $5 cbsz:{cbsz} blgp:{blgp} {osel}",
        constraints=cons,
        has_side_effects=False,
    )
    return Vec(op.result)


class MfmaScale16x16x128:
    """16x16x128 f8f6f4 MFMA with per-block E8M0 scale operands.

    Mirrors ``Mfma16x16x128`` but routes through the raw rocdl intrinsic so
    the (scale_a, scale_b) i32 operands can be supplied per call.
    """

    def __init__(self, n_tiles_a, n_tiles_b, asm_mma=False, cbsz=0, blgp=0):
        self.res_ty = Vec.make_type(4, fx.Float32)
        self.zero_value = Vec.filled(4, 0.0, fx.Float32)
        self.n_tiles_a = n_tiles_a
        self.n_tiles_b = n_tiles_b
        # opsel picks the packed dword's E8M0 byte (k%PACK); pack==1 -> stays 0.
        self.opsel = 0
        self.asm_mma = asm_mma
        self.cbsz = cbsz  # srcA fp8 format: 0=E4M3, 1=E5M2
        self.blgp = blgp  # srcB fp8 format: 0=E4M3, 1=E5M2

    def idx(self, i, j):
        return i * self.n_tiles_b + j

    def _do_mma(self, a, b, c, sa, sb):
        # operand order: a, b, c, cbsz, blgp, opsel_a, scale_a, opsel_b, scale_b
        if self.asm_mma:  # inline-asm scaled MFMA (co-schedules with asm tr8 loads)
            return _asm_mma_scale_do(a, b, c, sa, sb, self.opsel, self.cbsz, self.blgp)
        return rocdl.mfma_scale_f32_16x16x128_f8f6f4(
            self.res_ty,
            [a, b, c, self.cbsz, self.blgp, self.opsel, sa, self.opsel, sb],
        )

    def call(self, a, b, c, sa, sb):
        assert len(a) == self.n_tiles_a
        assert len(b) == self.n_tiles_b
        assert len(c) == self.n_tiles_a * self.n_tiles_b
        assert len(sa) == self.n_tiles_a
        assert len(sb) == self.n_tiles_b

        for i in range_constexpr(self.n_tiles_a):
            for j in range_constexpr(self.n_tiles_b):
                c[self.idx(i, j)] = self._do_mma(a[i], b[j], c[self.idx(i, j)], sa[i], sb[j])
        return c


class ScaleBComb:
    """Combined B scale loader (pairs with the combined-B preshuffle, layout 3:
    ``build_preshuffle_ab_kernel`` B region / C++ ``compute_preshuffle_scale_index``).

    One dwordx4 per lane returns [s0,s1,s2,s3]; (s0,s1)=b0 sub-tiles, (s2,s3)=b1.
    """

    def __init__(self, sp_tensor, dim, K, n_slabs=1, pack=1, k128p=None):
        self.K128 = K // 128  # number of K-groups (one i32 per K-iter)
        self.PACK = pack
        self.K128p = ceildiv(self.K128, self.PACK) if k128p is None else k128p
        self.lane = fx.thread_idx.x % 64
        # grp = (col//256)*4 + wn is block-strided, so the buffer holds cdiv(dim,256)*4
        # groups (matches the C++ preshuffle B sizing). A partial last 256-block reads
        # only its valid wn groups; OOB-col reads clamp to 0 and StoreC drops them.
        # dim%256==0 -> cdiv(dim,256)*4 == dim//64 (no change for aligned shapes).
        # n_slabs>1 (grouped): b_sp stacks G per-group slabs; load(slab=g) indexes group g.
        self.slab_elems = ((dim + 255) // 256) * 4 * self.K128p * 64 * 4  # i32 per group
        nbytes = self.slab_elems * n_slabs * 4  # int32 records
        self.rsrc = _buffer_ops.create_buffer_resource(sp_tensor, max_size=False, num_records_bytes=nbytes)

    def load(self, base, k, kbase=0, slab=0):
        """base: sb_base0 (b0 region col base). ``kbase``: packed-K base of the group's own
        region (0 = one global packing). Returns 4 i32 (b0:0,1  b1:2,3)."""
        grp = (base // 256) * 4 + (base % 256) // 32
        idx = ((grp * self.K128p + k // self.PACK + kbase) * 64 + self.lane) * 4 + slab * self.slab_elems
        v = Vec(_buffer_ops.buffer_load(self.rsrc, idx, vec_width=4, dtype=T.i32))
        return [v[i].ir_value() for i in range_constexpr(4)]


class ScaleS2R:
    """Per-lane E8M0 scale loader for v_mfma_scale_f32_16x16x128 (preshuffled). The host
    pre-shuffles the raw E8M0 [DIM, K//32] so each wave's 64 lanes read 64 contiguous dwords
    with no per-lane ALU; the A-operand preshuffle comes from ``build_preshuffle_ab_kernel``."""

    # ``_emit_lds_repack`` emits one fixed layout regardless of who reads it: GROUP_ROWS rows
    # per group, GROUP_TILES dwords per lane, dword s holding row s*16 + lane%16. A wave with
    # n_tiles < GROUP_TILES owns a sub-tile of a group, so it offsets into that layout instead
    # of striding by its own 16*n_tiles -- the two only agree at n_tiles == GROUP_TILES.
    GROUP_ROWS = 64
    GROUP_TILES = GROUP_ROWS // 16

    def __init__(self, sp_tensor, dim, K, n_tiles, pack=1, k128p=None):
        # Sub-tiles are contiguous per lane, so one buffer_load covers them only while a wave
        # stays inside a single group; n_tiles past GROUP_TILES would straddle two.
        assert n_tiles in (1, 2, 4), f"ScaleS2R n_tiles must sub-divide {self.GROUP_TILES}, got {n_tiles}"
        self.K128 = K // 128  # number of K-groups (one i32 per K-iter)
        self.PACK = pack
        self.K128p = ceildiv(self.K128, self.PACK) if k128p is None else k128p
        self.n_tiles = n_tiles
        self.lane = fx.thread_idx.x % 64  # == (lane//16)*16 + lane%16
        # cdiv (not floor): a non-GROUP_ROWS-multiple ``dim`` (general M) still needs the
        # partial last 64-row group resident so its valid rows read real scales; the
        # group's OOB rows were preshuffle-masked to 0 and StoreC drops their output.
        nbytes = ceildiv(dim, self.GROUP_ROWS) * self.K128p * 64 * self.GROUP_TILES * 4  # int32 records
        self.rsrc = _buffer_ops.create_buffer_resource(sp_tensor, max_size=False, num_records_bytes=nbytes)

    def load(self, base, k, kbase=0):
        """base: runtime global row/col base for this (region, wave). Returns n_tiles i32
        (packed dword for K-group kbase + k//PACK; caller selects byte k%PACK via MFMA
        op_sel). ``kbase``: packed-K base of the group's own region (0 = global packing)."""
        grp = base // self.GROUP_ROWS
        idx = ((grp * self.K128p + k // self.PACK + kbase) * 64 + self.lane) * self.GROUP_TILES
        if self.n_tiles != self.GROUP_TILES:  # a full-group wave always starts at sub-tile 0
            idx = idx + (base % self.GROUP_ROWS) // 16  # first dword of the sub-tile it owns
        v = Vec(_buffer_ops.buffer_load(self.rsrc, idx, vec_width=self.n_tiles, dtype=T.i32))
        return [v[i].ir_value() for i in range_constexpr(self.n_tiles)]


# ── Reusable fp8 GEMM primitives (store, K-tail mask, value-attrs, AGPR MFMA, XCD
#    remap, LDS-ptr/transpose loaders, swizzle), shared by dense and grouped.


# gfx9 DPP controls: ROW_SHR|n shifts right by n within a 16-lane row; ROW_BCAST15/31 feed a row's last lane into following rows.
def wave_rank_desc_stable(v, lane, n_entries):
    """Descending, tie-stable rank of a wave-resident i32 table (lane i holds entry i):
    ``rank_j = #{i: v_i > v_j} + #{i < j: v_i == v_j}``, the permutation a stable descending
    argsort produces. Lanes past ``n_entries`` must hold a value below every real entry."""
    one, zero = fx.Int32(1), fx.Int32(0)
    rank = zero
    for i in range_constexpr(n_entries):
        vi = _readlane_i32(v, i)
        rank = rank + arith.select(vi > v, one, zero)
        rank = rank + arith.select(vi == v, arith.select(fx.Int32(i) < lane, one, zero), zero)
    return rank


def wave_lane_with_rank(rank, slot):
    """The one lane whose rank equals the wave-uniform ``slot``.  The ballot mask is one-hot,
    so a population count of the mask minus one is its bit index -- no s_ff1 intrinsic."""
    m = _res_of(rocdl.ballot(res=ir.IntegerType.get_signless(64), pred=_raw(rank == slot)))
    n = _res_of(_llvm.intr_ctpop(_raw(ArithValue(m) - fx.Int64(1))))
    return ArithValue(arith.trunci(T.i32, n))


class StoreCPerTensor:
    """Scalar output store: out = (acc [* a_scale * b_scale]).to(out_ty). Shared by the
    per-tensor and mxfp8 GEMMs; scales optional (folded by the scaled MMA when None). Output
    re-based per row band in 64-bit index; see col_safe/c_base/trans/beta_is_one on __init__."""

    stages_lds = False  # subclasses that borrow LDS need the caller to fence its owner off

    def __init__(
        self,
        A_scale,
        B_scale,
        C,
        c_rows,
        c_cols,
        c_idx_fn,
        n_tiles_a,
        n_tiles_b,
        out_ty,
        elem_fn=None,
        col_safe=False,
        store_aux=0,
        trans=False,
        c_base=None,
        beta_is_one=False,
        accum_mask=None,
        rd_base=None,
        rd_rows=None,
        rd_shift=None,
        scale=None,
    ):
        self.beta_is_one = beta_is_one
        self.c_rows = c_rows
        self.c_cols = c_cols
        self.col_safe = col_safe
        # trans: transposed scalar store for the A/B-swapped wgrad swap_n boundary body (frag row=N, col=M, written C[m,n]); square OUT_M==OUT_N tiles only.
        self.trans = trans
        self.store_aux = store_aux
        self.lane_id = fx.thread_idx.x % 64
        self.c_idx_fn = c_idx_fn
        self.n_tiles_a = n_tiles_a
        self.n_tiles_b = n_tiles_b
        self.out_ty = out_ty
        # Element byte width drives the row-band address arithmetic; fp32 accum targets store 4B.
        self.out_bytes = 4 if out_ty is fx.Float32 else 2
        # Runtime predicate for the accumulate: the deep-K wgrad picks C vs the split scratch
        # on the SRD base at runtime, and only the C piece may add the read-back -- a banked
        # slice that added its scratch back would fold the previous launch's partial in.
        self.accum_mask = accum_mask
        # Read-back source, when it is not the store target: the deep-K wgrad's leading piece adds
        # a peer piece's scratch band into its own accumulators, so the beta=1 load rides a
        # different buffer, row origin and bound than the C store. rd_rows=0 = nothing to add.
        self.rd_base = rd_base
        self.rd_rows = rd_rows
        self.rd_shift = rd_shift
        # Optional f32->f32 epilogue node chain (bias/act), post-scale pre-cast.
        self.elem_fn = elem_fn
        self.scaled = A_scale is not None
        self._scale_pre = scale  # a_scale*b_scale a caller hoisted out of its tile loop
        self.c_base = _buffer_ops.extract_base_index(C) if c_base is None else c_base  # byte base address
        if self.scaled and scale is None:
            gSA = fx.rocdl.make_buffer_tensor(A_scale, max_size=False, num_records_bytes=4)  # 1 fp32
            gSB = fx.rocdl.make_buffer_tensor(B_scale, max_size=False, num_records_bytes=4)  # 1 fp32
            self.sa_div = fx.logical_divide(gSA, fx.make_layout(1, 1))
            self.sb_div = fx.logical_divide(gSB, fx.make_layout(1, 1))
            self.scale_atom_1 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
            self.reg_f32_1 = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Float32)
        self._scale_v = None

    def _load_scalar(self, div):
        fx.copy(self.scale_atom_1, fx.slice(div, (None, fx.Int32(0))), self.reg_f32_1)
        return Vec(fx.memref_load_vec(self.reg_f32_1))[0]

    def _scale(self):
        """a_scale*b_scale, a hoisted value used as is or else loaded once per emitting block so
        the quadrant stores share one instance. Cached per MLIR block: sibling regions each get
        their own load, since a value in one does not dominate a use in another."""
        if not self.scaled:
            return None
        if self._scale_pre is not None:
            return self._scale_pre
        blk = ir.InsertionPoint.current.block
        if self._scale_v is None or self._scale_v[0] != blk:
            self._scale_v = (blk, self._load_scalar(self.sa_div) * self._load_scalar(self.sb_div))
        return self._scale_v[1]

    def flush(self):
        """Emit whatever a subclass left queued; a store that lands in its own call has none."""

    def _pack(self, lo, hi):
        """(lo, hi) as one dword of out_ty; bf16 takes the single packed convert."""
        if const_expr(self.out_ty is fx.BFloat16):
            return rocdl.cvt_pk_bf16_f32(lo, hi)
        pair = Vec.from_elements([lo.to(self.out_ty), hi.to(self.out_ty)], self.out_ty)
        return arith._to_raw(pair.bitcast(fx.Int32)[0])

    def _row_col(self, ti, i, tj, base_col):
        """Element address of the value at fragment (ti, tj), row ``i`` of this lane's four."""
        return (ti * 16 + (self.lane_id // 16) * 4 + i) * self.c_cols + self._col_of(ti, i, tj, base_col)

    def _col_of(self, ti, i, tj, base_col):
        """N coordinate of the value at fragment (ti, tj): what a column mask is taken over."""
        return base_col + tj * 16 + self.lane_id % 16

    def _read_back(self, rsrc, ti, i, tj, base_row, base_col):
        """One beta=1 read-back load. ``trans`` swaps the fragment axes (row = N, col = M), so
        the element still lands at C[m, n] and the N bound moves with (ti, i) instead of tj."""
        if self.trans:
            n = base_row + ti * 16 + (self.lane_id // 16) * 4 + i  # base_row is the N origin here
            off = (tj * 16 + self.lane_id % 16) * self.c_cols + n
        else:
            n = self._col_of(ti, i, tj, base_col)
            off = self._row_col(ti, i, tj, base_col)
        return _buffer_ops.buffer_load(
            rsrc,
            off,
            vec_width=1,
            dtype=self.out_ty.ir_type,
            mask=None if self.col_safe else n < self.c_cols,
        )

    def prefetch(self, base_row, base_col):
        """Read C back in value order, so a subclass indexes it the way it indexes accumulators.
        Every load is in flight before the first store waits on one; masked-out lanes read OOB
        (0) and their store is dropped, so the read-back needs no extra bounds logic."""
        if not const_expr(self.beta_is_one):
            return None
        band_row = base_col if self.trans else base_row  # trans pins the band to M
        if const_expr(self.rd_shift is not None):
            band_row = band_row + self.rd_shift
        rsrc = make_row_band_resource(
            self.c_base if self.rd_base is None else self.rd_base,
            band_row,
            self.c_rows if self.rd_rows is None else self.rd_rows,
            self.c_cols,
            self.out_bytes,
        )
        return [
            [
                [self._read_back(rsrc, ti, i, tj, base_row, base_col) for i in range_constexpr(4)]
                for tj in range_constexpr(self.n_tiles_b)
            ]
            for ti in range_constexpr(self.n_tiles_a)
        ]

    def _accum(self, val, prev, ti, tj, i):
        """Add the read-back before the cast, so the accumulate rounds exactly once."""
        if prev is None:
            return val
        add = self.out_ty(prev[ti][tj][i]).to(fx.Float32)
        if self.accum_mask is not None:
            add = fx.Float32(arith.select(_raw(self.accum_mask), _raw(add), _raw(fx.Float32(0.0))))
        return val + add

    def store(self, c_frag, base_row, base_col, prev=None):
        scale = self._scale()
        if const_expr(self.beta_is_one) and prev is None:
            prev = self.prefetch(base_row, base_col)
        if self.trans:
            return self._store_trans(c_frag, base_row, base_col, scale, prev)
        # buffer_store row-band path (int64-safe); the band SRD is pinned to SGPRs inside.
        rsrc = make_row_band_resource(self.c_base, base_row, self.c_rows, self.c_cols, self.out_bytes)
        col0 = base_col + self.lane_id % 16
        for ti in range_constexpr(self.n_tiles_a):
            row_local = ti * 16 + (self.lane_id // 16) * 4  # relative to base_row
            # One byte address per row: the fragment column step rides the store's 12-bit immediate.
            row_off = [((row_local + i) * self.c_cols + col0) * self.out_bytes for i in range_constexpr(4)]
            for tj in range_constexpr(self.n_tiles_b):
                col_valid = None if self.col_safe else (col0 + tj * 16) < self.c_cols
                vec_f32 = Vec(c_frag[self.c_idx_fn(ti, tj)])
                if self.scaled:
                    vec_f32 = vec_f32 * scale  # wave-uniform scale packs to v_pk_mul_f32
                for i in range_constexpr(4):
                    val = vec_f32[i]
                    if self.elem_fn is not None:
                        val = self.elem_fn(val)  # bias/act epilogue node chain
                    val = self._accum(val, prev, ti, tj, i).to(self.out_ty)
                    off = row_off[i] if tj == 0 else row_off[i] + tj * 16 * self.out_bytes
                    _buffer_ops.buffer_store(
                        val,
                        rsrc,
                        off,
                        mask=col_valid,
                        cache_modifier=self.store_aux,
                        offset_is_bytes=True,
                    )

    def _store_trans(self, c_frag, base_row, base_col, scale, prev=None):
        """Transposed twin of store() for the A/B-swapped wgrad boundary body: c_frag holds
        acc[n,m], base_row = N origin, base_col = M origin (band pinned to M rows). Same scalar
        buffer_store path and value math -- only the global address is transposed."""
        rsrc = make_row_band_resource(self.c_base, base_col, self.c_rows, self.c_cols, self.out_bytes)
        for ti in range_constexpr(self.n_tiles_a):
            n_local = ti * 16 + (self.lane_id // 16) * 4  # a-side -> N (col within band)
            for tj in range_constexpr(self.n_tiles_b):
                m_in_band = tj * 16 + self.lane_id % 16  # b-side -> M (row within band)
                vec_f32 = Vec(c_frag[self.c_idx_fn(ti, tj)])
                if self.scaled:
                    vec_f32 = vec_f32 * scale
                for i in range_constexpr(4):
                    n = base_row + n_local + i
                    n_valid = None if self.col_safe else n < self.c_cols
                    val = vec_f32[i]
                    if self.elem_fn is not None:
                        val = self.elem_fn(val)
                    val = self._accum(val, prev, ti, tj, i).to(self.out_ty)
                    off = (m_in_band * self.c_cols + n) * self.out_bytes
                    _buffer_ops.buffer_store(
                        val, rsrc, off, mask=n_valid, cache_modifier=self.store_aux, offset_is_bytes=True
                    )

    def store_swiglu(self, gate_frag, up_frag, base_row, base_col, clamp_limit, gate_out, up_out):
        """Store ``silu(gate) * up``, and the two pre-activations it was built from.

        ``gate_frag`` and ``up_frag`` are the two N-halves of one 256-wide tile
        after the weight's N axis has been packed as ``[gate_128 | up_128 | ...]``.
        The product is half as wide as that tile, so ``c_cols`` is the GLU width.
        ``gate_out`` and ``up_out`` receive the unclamped GEMM results at that
        same width. The SiLU derivative reads those, so the backward does not
        rerun the GEMM. The clamp is applied only to the product.
        """
        from jax_flydsl.kernels.grouped_gemm.glu_epilogue_helper import _glu_act, _glu_clamp

        rsrc = make_row_band_resource(self.c_base, base_row, self.c_rows, self.c_cols, 2)
        gsrc = make_row_band_resource(
            _buffer_ops.extract_base_index(gate_out), base_row, self.c_rows, self.c_cols, 2
        )
        usrc = make_row_band_resource(
            _buffer_ops.extract_base_index(up_out), base_row, self.c_rows, self.c_cols, 2
        )
        for ti in range_constexpr(self.n_tiles_a):
            row_local = ti * 16 + (self.lane_id // 16) * 4
            for tj in range_constexpr(self.n_tiles_b):
                col = base_col + tj * 16 + self.lane_id % 16
                col_valid = col < self.c_cols
                gvec = Vec(gate_frag[self.c_idx_fn(ti, tj)])
                uvec = Vec(up_frag[self.c_idx_fn(ti, tj)])
                for i in range_constexpr(4):
                    g = gvec[i]
                    u = uvec[i]
                    off = ((row_local + i) * self.c_cols + col) * 2
                    _buffer_ops.buffer_store(g.to(self.out_ty), gsrc, off, mask=col_valid, offset_is_bytes=True)
                    _buffer_ops.buffer_store(u.to(self.out_ty), usrc, off, mask=col_valid, offset_is_bytes=True)
                    gc, uc, _, _ = _glu_clamp(g, u, clamp_limit)
                    val = (_glu_act(gc, "silu") * uc).to(self.out_ty)
                    _buffer_ops.buffer_store(val, rsrc, off, mask=col_valid, offset_is_bytes=True)


def make_value_attrs(waves_per_eu, agpr_alloc, fwg):
    """Kernel value_attrs. agpr_alloc: 0 = compiler default; N>0 = force exactly
    N AGPRs ("N,N"); -N = allow up to N ("0,N")."""
    d = {"rocdl.waves_per_eu": waves_per_eu, "rocdl.flat_work_group_size": fwg}
    if agpr_alloc != 0:
        if agpr_alloc < 0:
            alloc = f"0,{-agpr_alloc}"
        else:
            alloc = f"{agpr_alloc},{agpr_alloc}"
        # gpu.func -> llvm.func lowering drops a bare "passthrough"; the "llvm." prefix carries it over.
        d["llvm.passthrough"] = [
            ["amdgpu-agpr-alloc", alloc],
            ["amdgpu-mfma-vgpr-form", "false"],
        ]
    return d


def xcd_remap_pid(pid, total_pids, num_xcd):
    """Remap the tile id so same-XCD workgroups gather into one contiguous
    block, keeping each XCD's L2 reuse within that XCD. Bijection over
    [0, total_pids); identity when num_xcd <= 1."""
    if num_xcd <= 1:
        return pid
    per_xcd = total_pids // num_xcd  # floor
    rem = total_pids - per_xcd * num_xcd
    xcd = pid % num_xcd
    local = pid // num_xcd
    offset = xcd * per_xcd + arith.select(xcd < rem, xcd, rem)
    return offset + local


def group_m_tile_decode(tile, n_blocks_m, n_blocks_n, group_m):
    """Decode a tile id to (block_m, block_n), walking ``group_m`` row blocks before advancing
    the column block so co-resident workgroups share B column blocks. Shrunk to a divisor of
    n_blocks_m so the last super-tile is not ragged; group_m <= 1 is the plain row-major decode."""
    while group_m > 1 and n_blocks_m % group_m:
        group_m //= 2  # shrink to a divisor so the last super-tile is not ragged
    if group_m <= 1:
        return tile // n_blocks_n, tile % n_blocks_n
    in_group = tile % (group_m * n_blocks_n)
    block_m = group_m * (tile // (group_m * n_blocks_n)) + in_group % group_m
    return block_m, in_group // group_m


def make_row_band_resource(c_base, base_row, c_rows, c_cols, elem_bytes, span_rows=None):
    """Buffer resource re-based at this workgroup's row band [base_row, c_rows) in 64-bit index
    arith, so a 32-bit offset only spans the band (handles M*N > 2^31). base/num_records are
    pinned to SGPRs via ``_readfirstlane_i32`` to stop the SRD waterfalling every buffer_store.

    ``span_rows`` clips num_records to the rows the caller actually writes. The bound is the
    same either way, but it puts a known ceiling on the in-range offsets, which is what lets
    a caller drop a lane by sending its offset past that ceiling instead of masking."""
    elem = arith.index(elem_bytes)
    cols_i = _as_index(c_cols)
    row_i = _as_index(base_row)
    rows_i = _as_index(c_rows)
    row_c = arith.minui(row_i, rows_i)
    band_base = c_base + row_c * cols_i * elem
    # cap at 0x7FFFFFFF so a masked-out buffer_store (voffset=0x7FFFFFFF) is always OOB
    _live = rows_i - row_c
    if span_rows is not None:
        _live = arith.minui(_live, arith.index(span_rows))
    nrec = arith.minui(_live * cols_i * elem, arith.index(0x7FFFFFFF))
    band_base_i64 = _readfirstlane_i32(arith.index_cast(T.i64, band_base))
    nrec_pinned = arith.index_cast(T.index, _readfirstlane_i32(arith.index_cast(T.i64, nrec)))
    return _buffer_ops.create_buffer_resource_from_addr(band_base_i64, num_records_bytes=nrec_pinned)


def make_row_band_resource_div(c_base, base_row, c_rows, c_cols, elem_bytes):
    """Divergent-``base_row`` variant of ``make_row_band_resource`` (each lane owns a distinct
    row): same 64-bit re-base but the SRD base is a VGPR so the buffer op WATERFALLS. Use only
    when ``base_row`` is genuinely per-lane; base_row past c_rows -> 0 records (drop)."""
    elem = arith.index(elem_bytes)
    cols_i = _as_index(c_cols)
    row_i = _as_index(base_row)
    rows_i = _as_index(c_rows)
    row_c = arith.minui(row_i, rows_i)
    band_base = c_base + row_c * cols_i * elem
    nrec = arith.minui((rows_i - row_c) * cols_i * elem, arith.index(0x7FFFFFFF))
    band_base_i64 = arith.index_cast(T.i64, band_base)
    return _buffer_ops.create_buffer_resource_from_addr(band_base_i64, num_records_bytes=nrec)


# E8M0 scale preshuffle (FlyDSL, LDS-tiled): raw E8M0 [DIM,K//32] -> preshuffled int32.
# Tile by k: coalesced load of 64 rows x KT cols into LDS, coalesced dwordx4 store of the
# [KT,64,4] block (wave-lane transpose via LDS, both DRAM sides coalesced). n_tiles=4.
#
# The preshuffle is NOT a standalone launch: ``build_preshuffle_ab_kernel`` returns the
# bare @flyc.kernel so the mxfp8 GEMM can launch it + the gemm kernel from ONE @flyc.jit
# host stub (turbo-style single dispatch, scales repacked into a caller-owned workspace
# in stream order right before the gemm reads them -- no separate Python/launch dispatch).


def emit_if_then(cond, then_fn):
    """Emit a dynamic ``if cond: then_fn()`` (the body-only AST rewrite's primitive).

    ``then_fn`` must take no arguments, and closing over a loop variable in it is unsafe unless the
    call is immediate -- build a zero-arg emitter per iteration instead."""
    ReplaceIfWithDispatch.scf_if_dispatch(cond, then_fn)


def emit_for(stop, body, start=None, step=None):
    """Emit a dynamic ``for i in range(start, stop, step): body(i)``, ``i`` a signed Int32.

    ``start`` / ``step`` default to 0 / 1, i.e. plain ``range(stop)``."""
    InsertEmptyYieldForSCFFor.scf_for_dispatch(
        fx.Int32(0) if start is None else start,
        stop,
        fx.Int32(1) if step is None else step,
        lambda iv, _names: body(fx.arith.ArithValue(iv, signed=True)),
    )


def _emit_lds_repack(
    is_a,
    grp,
    k0,
    tile,
    rin,
    rout,
    dim,
    K128,
    KT,
    tid,
    BLK,
    rd_base=0,
    wr_base=0,
    pack=1,
    kbound=None,
    k128p=None,
    comb=None,
    wide=0,
    bperm=False,
):
    # LDS-tiled transpose body (one workgroup, one (grp,k-chunk)). rd_base/wr_base
    # (default 0) shift the flat read/write offset to a group's slab (0 = dense).
    # kbound (default K128) bounds this chunk's k index; k128p (default ceildiv(K128,pack)) is the output k-stride, so the variable-K wgrad packs each group from its own k0.
    # comb (B only, default (256,128)) is the (tile-block, second-half) row stride pair: a
    # group already interleaves the block's two 128-column halves, which is what lets the
    # reader split one ScaleBComb load in two. Widening the second stride past the block
    # makes those halves two distant bands -- the fused GLU's gate and up.
    NT = 4
    CB_BLK, CB_HALF = comb if comb is not None else (256, 128)
    TILE = 64 * KT
    assert KT % pack == 0 and TILE % BLK == 0 and ((KT // pack) * 64) % BLK == 0
    # A vector-staged lane run spans one row under one bound, so the variable-K callers,
    # which pass their own, keep the scalar form.
    assert not (wide & 1) or (TILE % (BLK * pack) == 0 and kbound is None)
    assert not (wide & 2) or pack == 4
    # The row pairing is an involution inside a 32-row block of the packed B layout, so it
    # only holds while the two halves stay adjacent inside the block.
    assert not bperm or (CB_BLK, CB_HALF) == (256, 128)
    KBND = K128 if kbound is None else kbound
    VW = pack if (wide & 1) else 1
    for i in range_constexpr(TILE // (BLK * VW)):
        idx = (tid + i * BLK) * VW
        rr = idx // KT
        kk = idx % KT
        gk = k0 + kk
        if is_a:
            grow = grp * 64 + rr  # A: rows grp*64 + (s*16+r)
        else:
            s = rr // 16  # B-comb: row = nblk*CB_BLK + wn*32 + OFF[s] + rinner
            # bperm: the scale must follow the column the fragment now carries.
            if const_expr(bperm):
                off = (s // 2) * fx.Int32(CB_HALF) + (s % 2)
                grow = (grp // 4) * CB_BLK + (grp % 4) * 32 + off + (rr % 16) * 2
            else:
                off = (s % 2) * fx.Int32(16) + (s // 2) * fx.Int32(CB_HALF)
                grow = (grp // 4) * CB_BLK + (grp % 4) * 32 + off + (rr % 16)
        dw = _buffer_ops.buffer_load(
            rin,
            grow * K128 + gk + rd_base,
            vec_width=VW,
            dtype=T.i32,
            mask=(gk < KBND) & (grow < dim),
        )
        fx.make_view(fx.add_offset(tile.ptr, fx.make_int_tuple(idx)), fx.make_layout(VW, 1)).store(
            Vec(dw) if const_expr(VW > 1) else Vec.from_elements([fx.Int32(dw)], fx.Int32)
        )
    _lds_barrier()
    # Packed store: pack PACK consecutive K-iters into one output dword per lane (the
    # reader mirrors this via kk=k//PACK + MFMA op_sel). PACK=1 = unpacked.
    PACK = pack
    K128p = ceildiv(K128, PACK) if k128p is None else k128p
    NGP = KT // PACK  # packed groups produced per KT-chunk
    NOUTp = NGP * 64
    for j in range_constexpr(NOUTp // BLK):
        ol = tid + j * BLK
        kkp = ol // 64
        lane = ol % 64
        r = lane % 16
        sh = (lane // 16) * fx.Int32(8)
        gkp = (k0 // PACK) + kkp
        if const_expr(wide & 2):
            # v_perm_b32 takes a byte from two dwords: two beat PACK shift-mask-or chains.
            sel_lo = fx.Int32(0x0C0C0400) + (lane // 16) * fx.Int32(0x0101)
            sel_hi = fx.Int32(0x04000C0C) + (lane // 16) * fx.Int32(0x01010000)
        elems = []
        for s in range_constexpr(NT):
            so = (s * 16 + r) * KT + kkp * PACK
            src = [
                fx.Int32(
                    Vec(
                        fx.make_view(
                            fx.add_offset(tile.ptr, fx.make_int_tuple(so + bb)), fx.make_layout(1, 1)
                        ).load()
                    )[0]
                )
                for bb in range_constexpr(PACK)
            ]
            if const_expr(wide & 2):
                lo = rocdl.perm_b32(_raw(src[1]), _raw(src[0]), _raw(sel_lo))
                hi = rocdl.perm_b32(_raw(src[3]), _raw(src[2]), _raw(sel_hi))
                packed = fx.Int32(lo) | fx.Int32(hi)
            else:
                packed = fx.Int32(0)
                for bb in range_constexpr(PACK):
                    packed = packed | (((src[bb] >> sh) & fx.Int32(0xFF)) << fx.Int32(bb * 8))
            elems.append(packed)
        vec = Vec.from_elements(elems, fx.Int32)
        _buffer_ops.buffer_store(
            vec.ir_value(),
            rout,
            ((grp * K128p + gkp) * 64 + lane) * 4 + wr_base,
            mask=(k0 + kkp * PACK) < KBND,
        )


# Reusable bf16 GEMM primitives for the {gemm,grouped_gemm}_bf16_kernel.py pair (mfma
# 32x32x16 / 16x16x32, tr_b16 loaders, swizzle, store). bf16 counterpart of the fp8 block.
BLOCK_K = 64  # K depth per LDS tile (exported to the bf16 kernels)


def make_fp16_bf16_buffer_tensor(arg):
    return fx.rocdl.make_buffer_tensor(arg, max_size=False)


def compute_global_swizzle_bf16(lane_id, wave_id, K, n_rounds, row_step=1, pair_span=0):
    """Per-lane global element offsets feeding one LDS chunk of a [rows, K] operand.
    ``row_step`` strides the global row and ``pair_span`` permutes it within a group, both so a
    reader holds even and odd output columns; neither changes the rows a chunk fetches."""
    offsets = []
    n_waves = fx.block_dim.x // 64
    for r in range_constexpr(n_rounds):
        row = lane_id // 8 + wave_id * 8 + r * (n_waves * 8)
        col_byte = (lane_id % 8) * 16
        _, c = swizzle_128(row, col_byte)
        g_row = row
        if const_expr(pair_span):
            half = pair_span // 2
            t = row % pair_span
            g_row = (row - t) + (t % half) * 2 + t // half
        offsets.append(g_row * (row_step * K) + c // 2)
    return offsets


def compute_global_swizzle_nn_bf16_wide(lane_id, wave_id, c_n, n_steps):
    """``compute_global_swizzle_nn_bf16`` re-laned so one G2S instruction covers fewer, wider
    k-rows: enough lanes per row to fill a cache line, cutting requests for the same bytes.
    It permutes the tr16 pieces but not their contents; ``S2RLoaderTr16x32Bf16Wide`` reads it."""
    offsets = []
    n_waves = fx.block_dim.x // 64
    kloc = (lane_id // 2) % 8
    n_in = (lane_id // 16) * 16 + (lane_id % 2) * 8
    for step in range_constexpr(n_steps):
        idx = wave_id + step * n_waves
        n64 = idx // 8
        ks8 = idx % 8
        offsets.append((ks8 * 8 + kloc) * c_n + n64 * 64 + n_in)
    return offsets


def _packed_ds_read_tr16(base_ptr, byte_offsets):
    n = len(byte_offsets)
    v2i32 = ir.VectorType.get([2], ir.IntegerType.get_signless(32))
    struct_t = _llvm.StructType.get_literal([v2i32] * n)
    asm = "\n".join(f"ds_read_b64_tr_b16 ${k}, ${n} offset:{byte_offsets[k]}" for k in range(n))
    # The block must drain its own reads: the backend cannot see that opaque asm started LDS
    # traffic, so it never waits on the destination registers before a consumer reads them.
    asm += "\ns_waitcnt lgkmcnt(0)"
    constraints = ",".join(["=&v"] * n + ["v"] + ["~{memory}"])
    op = _llvm.InlineAsmOp(
        res=struct_t,
        operands_=[_raw(base_ptr)],
        asm_string=asm,
        constraints=constraints,
        has_side_effects=True,
    )
    return [Vec(_llvm.extractvalue(v2i32, op.result, [k])).bitcast(fx.BFloat16) for k in range(n)]


class _S2RLoaderBf16(_S2RLoaderBase):
    """Shared skeleton for the bf16 operand loaders (cf. _MfmaBf16): n_tiles output tiles, each
    a list of k-sub fragments. Subclasses supply the per-sub offset table and _tile(), whose LDS
    address math -- transposed ds_read_tr_b16 or swizzled load -- is too different to share."""

    def load(self, lds_src):
        return [self._tile(lds_src, i) for i in range_constexpr(self.n_tiles)]


class _MfmaBf16:
    """Grouped 16-bit-float mfma: accumulate n_tiles_a x n_tiles_b output tiles. The k-sub
    count is taken from each operand's fragment list (len(a[i])), so the atom's
    (m, n, inst_k) is the only shape this class needs -- no BLOCK_K coupling.

    ``elem_ty`` picks the operand format: BFloat16 -> mfma_*_bf16, Float16 -> mfma_*_f16. The
    two have the same shape, lane mapping and f32 accumulator, so everything feeding this --
    the g2s, the LDS image, the ds_read_tr_b16 fragments -- is a 16-bit bit-mover either way
    and needs no parallel path."""

    def __init__(self, n_tiles_a, n_tiles_b, m, n, inst_k, elem_ty=fx.BFloat16):
        self.atom = fx.make_mma_atom(fx.rocdl.MFMA(m, n, inst_k, elem_ty))
        acc_len = m * n // 64  # f32 accum lanes per wave
        self.accum_type = Vec.make_type(acc_len, fx.Float32)
        self.zero_value = Vec.filled(acc_len, 0.0, fx.Float32)
        self.acc_len = acc_len
        self.n_tiles_a = n_tiles_a
        self.n_tiles_b = n_tiles_b

    def idx(self, i, j):
        return i * self.n_tiles_b + j

    def call(self, a, b, c):
        """a-tile outer, k-sub middle, b-tile inner: same instructions and chains, only the
        issue order, but it shortens the accumulator revisit distance and an a fragment's life.
        gfx950 forwards an accumulate chain at full rate, so the short distance costs no nops."""
        assert len(a) == self.n_tiles_a
        assert len(b) == self.n_tiles_b
        for i in range_constexpr(self.n_tiles_a):
            for ks in range_constexpr(len(a[0])):
                for j in range_constexpr(self.n_tiles_b):
                    t = self.idx(i, j)
                    c[t] = fly_dialect.mma_atom_call_ssa(
                        [self.accum_type], self.atom, a[i][ks], b[j][ks], c[t]
                    )
        return c


class Mfma16x16x32(_MfmaBf16):
    def __init__(self, n_tiles_a, n_tiles_b, elem_ty=fx.BFloat16):
        super().__init__(n_tiles_a, n_tiles_b, 16, 16, 32, elem_ty)


class S2RLoaderTr16x32Bf16Wide(_S2RLoaderBf16):
    """mfma_f32_16x16x32 operand via ds_read_tr_b16, reading what
    ``compute_global_swizzle_nn_bf16_wide`` wrote; chunk_stride must match that writer's.
    One asm block per operand, not per tile, so the scheduler can move the reads as a unit."""

    _SUB = (0, 2)

    def __init__(self, wave_idx, n_tiles, chunk_stride=1024):
        super().__init__(wave_idx, n_tiles)
        assert n_tiles in (1, 2, 4), "a load must not straddle a 4-tile chunk group"
        self.chunk_stride = chunk_stride

    def load(self, lds_src):
        octet, mm = self.lane_id // 16, self.lane_id % 16
        s_in_pair, kb = octet // 2, octet % 2
        base_tile = self.wave_idx * self.n_tiles
        sub0 = (base_tile // 4) * 8 + 2 * s_in_pair + kb
        row0 = (base_tile % 4) * 128 + mm * 4  # fold the quarter-chunk offset into the row
        step = 2 * (self._SUB[1] - self._SUB[0]) * self.chunk_stride
        base_i32 = fx.Int32(fx.ptrtoint(lds_src.ptr))
        ptr = _lds_ptr_from_i32(base_i32 + sub0 * self.chunk_stride + row0 * 2)
        offs = []
        for i in range_constexpr(self.n_tiles):
            offs += [i * 256, i * 256 + 128, i * 256 + step, i * 256 + step + 128]
        r = _packed_ds_read_tr16(ptr, offs)
        return [
            [
                r[4 * i].shuffle(r[4 * i + 1], list(range(8))),
                r[4 * i + 2].shuffle(r[4 * i + 3], list(range(8))),
            ]
            for i in range_constexpr(self.n_tiles)
        ]


def _load8_bf16(lds_src, byte_off):
    i8 = fx.recast_iter(fx.Uint8, lds_src.ptr)
    p = fx.add_offset(i8, fx.make_int_tuple(byte_off))
    v = fx.make_view(p, fx.make_layout(16, 1)).load()
    return v.bitcast(fx.BFloat16)


class S2RLoader16x16Bf16(_S2RLoaderBf16):
    """mfma_f32_16x16x32 operand, swizzled and non-transposed.  The atom spreads 64 lanes
    over 16 rows x 4 k-chunks, so a sub is one ds_read_b128 and halving the tile while
    doubling ``n_tiles`` keeps the read count and the bytes unchanged."""

    _K_BASE = (0, 32)

    def _tile(self, lds_src, i):
        m, kblk = self.lane_id % 16, self.lane_id // 16
        row = self.wave_idx * (self.n_tiles * 16) + i * 16 + m
        subs = []
        for c in range_constexpr(len(self._K_BASE)):
            col_byte = (self._K_BASE[c] + kblk * 8) * 2
            _, cs = swizzle_128(row, col_byte)
            subs.append(_load8_bf16(lds_src, row * 128 + cs))
        return subs


def _pack_out_pair(x0, x1, out_ty):
    """Two f32 accumulator values -> one dword holding them side by side in ``out_ty``."""
    if const_expr(out_ty is fx.Float16):
        return Vec.from_elements([x0.to(fx.Float16), x1.to(fx.Float16)], fx.Float16).bitcast(fx.Int32)[0]
    return rocdl.cvt_pk_bf16_f32(x0, x1)


class StoreCBf16:
    def __init__(self, C, c_rows, c_cols, out_ty, cache_modifier=0):
        self.c_rows = c_rows
        self.c_cols = c_cols
        self.lane_id = fx.thread_idx.x % 64
        self.out_ty = out_ty
        self.cache_modifier = cache_modifier
        c_nbytes = c_rows * c_cols * 2
        # Rebuild a rank-1 view: store indices are linear, so C's host rank must not leak in.
        c_ptr_ty = PointerType.get(elem_ty=out_ty.ir_type, address_space=AddressSpace.Global, alignment=16)
        c_base = ArithValue(arith.index_cast(T.i64, _buffer_ops.extract_base_index(C)), signed=True)
        c_lin = fx.Tensor(fx.make_view(fx.inttoptr(c_ptr_ty, c_base), fx.make_layout(c_rows * c_cols, 1)))
        gC = fx.rocdl.make_buffer_tensor(c_lin, max_size=False, num_records_bytes=c_nbytes)
        self.c_div = fx.logical_divide(gC, fx.make_layout(1, 1))
        self.out_atom_1 = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), out_ty)
        self.reg_out_1 = fx.make_rmem_tensor(fx.make_layout(1, 1), out_ty)
        self.c_rsrc = (
            create_buffer_resource(c_lin, max_size=False, num_records_bytes=c_nbytes)
            if cache_modifier
            else None
        )
        self.c_base = _buffer_ops.extract_base_index(C)  # byte base address
        self.oob = fx.Int32(c_rows * c_cols)  # out-of-bounds sink index

    def _store_masked(self, value, c_index, valid):
        """Store one element to c_index (masked to the OOB sink when invalid)."""
        idx = arith.select(valid, c_index, self.oob)
        val = value.to(self.out_ty)
        if self.cache_modifier:
            buffer_store(val, self.c_rsrc, fx.Int32(idx), cache_modifier=self.cache_modifier)
        else:
            fx.memref_store_vec(Vec.filled(1, val, self.out_ty), self.reg_out_1)
            fx.copy(self.out_atom_1, self.reg_out_1, fx.slice(self.c_div, (None, fx.Int32(idx))))

    def store(self, c_frag, base_row, base_col):
        n = self.lane_id % 32
        m_hi = (self.lane_id // 32) * 4
        col = base_col + n
        col_valid = col < self.c_cols
        for ti in range_constexpr(len(c_frag)):
            acc = Vec(c_frag[ti])
            for r in range_constexpr(16):
                row = base_row + ti * 32 + (r // 4) * 8 + m_hi + (r % 4)
                self._store_masked(acc[r], row * self.c_cols + col, col_valid)

    def store_band_pair16(self, frag_even, frag_odd, base_row, base_col, n_tiles_b, mask_cols=True):
        """Two 16x16 accumulators on neighbouring output columns (the feed interleaved the LDS
        column halves), packed into one dword store per row so a column tile's 16-lane run is 64
        contiguous bytes -- gfx950's write-request granularity.  ``n_tiles_b`` counts column tiles."""
        rsrc = make_row_band_resource(self.c_base, base_row, self.c_rows, self.c_cols, 2)
        n_tiles_a = len(frag_even) // n_tiles_b
        lane_col = self.lane_id % 16
        row_bytes = self.c_cols * 2
        col_ok = [
            (base_col + (j * 16 + lane_col) * 2 < self.c_cols) if mask_cols else None
            for j in range_constexpr(n_tiles_b)
        ]
        base_off = ((self.lane_id // 16) * 4) * row_bytes + (base_col + lane_col * 2) * 2
        for ti in range_constexpr(n_tiles_a):
            for r in range_constexpr(4):
                # One address per row; the column-tile step folds into the store immediate.
                off = base_off + (ti * 16 + r) * row_bytes
                for j in range_constexpr(n_tiles_b):
                    t = ti * n_tiles_b + j
                    packed = _pack_out_pair(Vec(frag_even[t])[r], Vec(frag_odd[t])[r], self.out_ty)
                    buffer_store(
                        Vec.from_elements([packed], fx.Int32).bitcast(self.out_ty),
                        rsrc,
                        off + j * 64,
                        mask=col_ok[j],
                        cache_modifier=self.cache_modifier,
                        offset_is_bytes=True,
                    )

    def store_band16(
        self, c_frags, base_row, base_col, col_step, n_tiles_a, n_tiles_b, row_bound, mask_n=False
    ):
        """Every accumulator quadrant sharing a row run, stored through one row-band SRD rather
        than per-element index arithmetic: bounding the resource lets the hardware drop the ragged
        rows.  The band base is wave-uniform, so the SRD stays in SGPRs and stores do not waterfall."""
        rsrc = make_row_band_resource(self.c_base, base_row, row_bound, self.c_cols, 2)
        lane_col = self.lane_id % 16
        col_ok = [
            [
                (base_col + q * col_step + j * 16 + lane_col < self.c_cols) if mask_n else None
                for j in range_constexpr(n_tiles_b)
            ]
            for q in range(len(c_frags))
        ]
        row_bytes = self.c_cols * 2
        base_off = ((self.lane_id // 16) * 4) * row_bytes + (base_col + lane_col) * 2
        for ti in range_constexpr(n_tiles_a):
            for r in range_constexpr(4):
                # One address per row; both column steps fold into the store immediate.
                off = base_off + (ti * 16 + r) * row_bytes
                for q in range_constexpr(len(c_frags)):
                    for j in range_constexpr(n_tiles_b):
                        val = Vec(c_frags[q][ti * n_tiles_b + j])[r].to(self.out_ty)
                        buffer_store(
                            val,
                            rsrc,
                            off + q * col_step * 2 + j * 32,
                            mask=col_ok[q][j],
                            cache_modifier=self.cache_modifier,
                            offset_is_bytes=True,
                        )

    def store_trans16(self, c_frag, group_idx, base_m, base_n, out_m, out_n, mask_m=False):
        """mask_m additionally drops m past out_m; needed only when OUT_M is not a BLOCK_M
        multiple, where an unmasked tail would spill into the next column's row run."""
        n = self.lane_id % 16
        m_hi = (self.lane_id // 16) * 4
        glob_n = base_n + n
        n_valid = glob_n < out_n
        row_base = (group_idx * out_n + glob_n) * out_m
        for ti in range_constexpr(len(c_frag)):
            acc = Vec(c_frag[ti])
            for r in range_constexpr(4):
                m = base_m + ti * 16 + m_hi + r
                valid = arith.andi(n_valid, m < out_m) if mask_m else n_valid
                self._store_masked(acc[r], row_base + m, valid)


# MXFP4 kernel helpers: lane-table group search (with its DPP scan primitives),
# power-of-two ceildiv/floordiv, and the XCD band remap.


def xcd_band_remap_pid(pid, total_pids, num_xcd, band):
    """Band-cyclic variant of ``xcd_remap_pid``: an XCD owns every ``num_xcd``-th run of
    ``band`` tiles, keeping intra-run L2 reuse while every XCD samples the full tile range.
    That balances a non-uniform per-tile cost the contiguous remap would strand on one XCD."""
    if num_xcd <= 1 or band <= 0:
        return pid
    assert num_xcd & (num_xcd - 1) == 0
    span = num_xcd * band
    local = floordiv_pow2(pid, num_xcd)
    xcd = pid - local * num_xcd
    rnd = local // band
    mapped = (rnd * num_xcd + xcd) * band + (local - rnd * band)
    return arith.select(pid < (total_pids // span) * span, mapped, pid)


