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
#
# Forked into jax-flydsl from AMD-AGI/Primus-Turbo
# (primus_turbo/flydsl/quantization/mxfp8_quant_flydsl.py). Upstream ROCm/FlyDSL
# does not ship this kernel at all.
#
# Local changes: the torch host wrappers are dropped (flydsl_call owns
# allocation, the stream, and the compile cache), which removes their per-shape
# caches with them; `in_elt` now maps a numpy/JAX dtype rather than a torch one.
# The `compile_grouped_qdual` builder is untouched, and its launcher already
# annotates every parameter, so nothing here needed rewriting for the bridge.
# The dense `compile_qdual` builder, which no op used, is removed.
###############################################################################

# Dual-cast mxfp8 quant emitting raw row-major E8M0 scales, bit-identical to the HIP
# quantize_mxfp8_dual. One coalesced tile load -> LDS feeds two concurrent halves: ROW casts fp8 +
# row E8M0, COL casts the transpose + stages it in LDS for a coalesced write-back + col E8M0.
# GEMM-side scale preshuffle is fused in the GEMM launch, not here.
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import arith, range_constexpr, rocdl
from jax_flydsl.kernels import buffer_ops as bo
from flydsl.expr import math as fm
from flydsl.expr.arith import ArithValue
from flydsl.expr.typing import T as _T
from flydsl.expr.typing import Vector as Vec

from jax_flydsl.kernels.gemm_helper import make_row_band_resource, make_row_band_resource_div

_CM = 1  # glc: bypass L2 on output stores
_OOB = 0x7FFFFFFF  # past-end buffer offset -> HW drops the access


def _cvt_pk_bf8_f32(res, src_a, src_b, old, word_sel, **kw):
    # flydsl.expr.rocdl wraps cvt_pk_fp8_f32 (snake-case + _to_ir on operands) but
    # re-exports cvt_pk_bf8_f32 as the raw generated op (no operand conversion). Mirror
    # the fp8 wrapper so e5m2 (bf8) can be called with flydsl exprs like e4m3.
    from flydsl._mlir.dialects.rocdl import cvt_pk_bf8_f32 as _op
    from flydsl.expr.rocdl import _to_ir

    return _op(res=res, src_a=_to_ir(src_a), src_b=_to_ir(src_b), old=_to_ir(old), word_sel=word_sel, **kw)


def fp8_params(out_fp8):
    """Per-output-format quant constants (val_to_add round-even bump, ep_sub bias, fp8 sat bound,
    packed f32->fp8 cvt), mirroring the C++ compute_tile_scale / cvt_f32x4_to_fp8x4."""
    if out_fp8 == "e5m2":
        return (1 << 20, 142, 57344.0, _cvt_pk_bf8_f32)
    return (1 << 19, 135, 448.0, rocdl.cvt_pk_fp8_f32)


def _sat(v, bound):
    # clamp a scalar f32 to +-fp8_max so a boundary round can't emit a NaN code;
    # matches the HIP saturating fp8 cast.
    F32 = fx.Float32
    return fm.clampf(v, F32(-bound), F32(bound))


def _bitcast(v, num_cls):
    """Reinterpret a scalar's bits as the Numeric class ``num_cls``.

    ``ArithValue.bitcast`` takes a Numeric subclass and hands one back, so this
    is a thin alias kept for the call sites below. Passing ``num_cls.ir_type``
    instead raises: the MLIR type is not a Numeric subclass.
    """
    return v.bitcast(num_cls)


def _ep(amax, va, sub):
    I32 = fx.Int32
    ai = _bitcast(amax, I32) + I32(va)
    ep = ((ai >> I32(23)) & I32(0x1FF)) - I32(sub)
    ep = (ep < I32(-127)).select(I32(-127), ep)
    ep = (ep > I32(128)).select(I32(128), ep)
    return I32(ep)


def in_elt(dtype):
    """Map a high-precision input dtype -> flydsl element class. The quant math is all f32;
    only the LDS tile + global load bit-width depends on it, so only bf16/fp16 are supported."""
    import numpy as np

    dtype = np.dtype(dtype)
    if dtype == np.dtype("float16"):
        return fx.Float16
    if dtype.name == "bfloat16":
        return fx.BFloat16
    raise ValueError(f"unsupported input dtype {dtype}; expected bfloat16 or float16")


def _decode_pid(pid, nbk, nbm, swz):
    """pid -> (br, bk). swz=False: row-major (br=pid//nbk). swz=True: column-major
    (bk=pid//nbm) so consecutive pids vary br. Python-level (NOT in the kernel body) so the
    compile-time branch isn't rewritten into runtime control flow by the AST rewriter."""
    if swz:
        bk = pid // nbm
        return pid - bk * nbm, bk
    br = pid // nbk
    return br, pid - br * nbk


def _ceil128(d):
    return ((d + 127) // 128) * 128


# ============================================================================
# Dense dual-cast quant, batched over B experts (B=1 covers the plain 2D case). Grid = B*NBM*NBK
# quantizes all experts of a uniform [B, M, K] input in ONE launch (no per-expert Python loop).
# Each workgroup handles one (batch, M-tile, K-tile) and rebases the input + 4 output bands by
# batch id + a per-batch scale byte base (all 0 for B=1).


def _load_i32_at(div, idx):
    """Read one int32 scalar at element ``idx`` (runtime fx value OR python const) from an
    i32 logical view. Mirrors the grouped GEMM's ``_load_i32`` (copy-atom -> rmem -> scalar)."""
    if isinstance(idx, int):
        idx = fx.Int32(idx)
    atom = fx.make_copy_atom(rocdl.BufferCopy32b(), fx.Int32)
    reg = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Int32)
    fx.copy(atom, fx.slice(div, (None, idx)), reg)
    return Vec(fx.memref_load_vec(reg))[0]


def _e8_or_one(amax, ep):
    """E8M0 biased byte: normally ep+127; when the block amax is 0 force 127 (=1.0),
    matching the HIP grouped zero-amax safe path (pad rows / all-zero real blocks)."""
    I32 = fx.Int32
    return (amax == fx.Float32(0.0)).select(I32(127), ep + I32(127))


def _col_store_res(band, base_index, tile_feat_base, gc, feat_local, num_feat, stride, tail_off):
    """64-bit-re-based SRD + i32 voffset for the col-major [num_feat, stride] store, picked at
    trace time (a kernel ``if`` would be rewritten to scf.if and drop the branch-local rsrc).
    band: uniform feature-band base (cheap, needs BKv*stride < 2^31); else per-feature-row
    divergent base (waterfalls, any size). gc>=num_feat bases 0 records -> HW drop."""
    if band:
        return make_row_band_resource(
            base_index, tile_feat_base, num_feat, stride, 1
        ), feat_local * stride + tail_off
    return make_row_band_resource_div(base_index, gc, num_feat, stride, 1), tail_off


def compile_grouped_qdual(
    total_M,
    N,
    G,
    M_pad_row,
    M_pad_col,
    elt=None,
    out_fp8="e4m3",
    pad_extra=4,
):
    """Compile the grouped dual-cast mxfp8 quant. Tile [bm=64 x bk=128] (bm=64 divides the
    128-aligned col-pad boundary so each tile stays in one group). Each WG computes its per-tile
    group metadata (RB/RO/RE/RIE) inline via an O(G) offset scan (no prologue kernel). Shapes baked."""
    if elt is None:
        elt = fx.BFloat16
    va, ep_sub, sat_bnd, cvt = fp8_params(out_fp8)
    N_pad = _ceil128(N)
    assert N % 32 == 0
    assert M_pad_col % 128 == 0 and M_pad_row % 64 == 0
    # bm=64,bk=128 (512 thr): the robust grouped choice -- the bm=128 dense big-tile is neutral/
    # worse here (the 4 per-tile scalar metadata loads need occupancy to hide, bm=128 starves it).
    bm, bk, nth = 64, 128, 512
    assert bm * bk == 16 * nth and 128 % bm == 0 and bm % 32 == 0 and bk % 32 == 0
    BMv, BKv, NTHv = bm, bk, nth
    HALF = NTHv // 2
    PAD_L = BKv + pad_extra
    LMASK = N_pad != N
    NBK = N_pad // BKv
    NBM = M_pad_col // BMv
    NKB = BKv // 32
    NMB = BMv // 32
    DWPC = BMv // 4
    LDSC_DW = BKv * BMv // 4
    CW_ITERS_V = LDSC_DW // 4 // NTHv
    assert DWPC % 4 == 0
    SCALEN_ROW = N_pad // 32
    SCALEN_COL = M_pad_col // 32
    # Transposed-store re-base: cheap feature-band when the i32 voffset (< BKv*stride) can't
    # overflow, else per-feature-row divergent (waterfalls) for any size. See _col_store_res.
    COL_DATA_BAND = BKv * M_pad_col < (1 << 31)
    COL_SCALE_BAND = BKv * SCALEN_COL < (1 << 31)

    @flyc.kernel(known_block_size=[NTHv, 1, 1])
    def kern(
        X: fx.Tensor,
        Qr: fx.Tensor,
        ASp: fx.Tensor,
        AtQd: fx.Tensor,
        AtSp: fx.Tensor,
        GO: fx.Tensor,  # tight per-group offs (int32 view of int64 [G+1])
        LR: fx.Tensor,  # OUT: 64-padded per-group lens (int64 [G])
        GR: fx.Tensor,  # OUT: 64-padded per-group offs (int64 [G+1])
        LC: fx.Tensor,  # OUT: 128-padded per-group lens (int64 [G])
        GC: fx.Tensor,  # OUT: 128-padded per-group offs (int64 [G+1])
    ):
        I32 = fx.Int32
        BF = elt.ir_type
        F32 = fx.Float32
        z = I32(0)
        IRI = fx.Int32.ir_type

        @fx.struct
        class Smem:
            tile: fx.Array[elt, BMv * PAD_L, 16]
            ldsc: fx.Array[fx.Int32, LDSC_DW, 16]

        sm = fx.SharedAllocator().allocate(Smem).peek()
        tile = sm.tile
        ldsc = sm.ldsc
        t = fx.thread_idx.x
        pid = fx.block_idx.x
        br, bkc = _decode_pid(pid, I32(NBK), I32(NBM), False)
        base_m = br * I32(BMv)

        # ---- per-tile group metadata computed INLINE (no pad/meta prologue kernels):
        # each WG does the O(G) 64/128-padded-offset scan from GO (loaded to registers
        # first, no dependent load chain), yielding in_rebase / rowbase_out / real_end /
        # in_end. The pid==0 WG also emits the padded lens/offs outputs (threads t<=G). ----
        go_t = rocdl.make_buffer_tensor(GO, max_size=False, num_records_bytes=(G + 1) * 8)
        go_div = fx.logical_divide(go_t, fx.make_layout(1, 1))
        go_vals = [_load_i32_at(go_div, 2 * g) for g in range_constexpr(G + 1)]
        found = z
        go_orig_g = z
        go_orig_g1 = z
        go_row_g = z
        go_col_g = z
        acc_row = z
        acc_col = z
        # Search only. Every value below depends on base_m, which is uniform across
        # the workgroup, so this stays scalar. The per-thread cap_* outputs used to
        # be accumulated in this same loop -- four extra vector selects per group,
        # in every workgroup, for a result only pid==0 ever reads, which also forced
        # the whole scan into VGPRs. They now live in the pid==0 branch below.
        #
        # This scan is the dominant cost at MoE shapes, not the quantization it
        # guards: fitting the padding sweep gives time = 0.228 + 0.375*factor ms,
        # i.e. 1.64x more scan than work, and holding the converted data fixed while
        # raising G from 8 to 128 costs 11.8x.
        for g in range_constexpr(G):
            prev = go_vals[g]
            nxt = go_vals[g + 1]
            ln = nxt - prev
            lrow = (ln + I32(63)) & I32(-64)  # align up; & not // so this is one op, not a divide
            lcol = (ln + I32(127)) & I32(-128)
            inq = (base_m >= acc_col) & (base_m < acc_col + lcol)
            go_col_g = arith.select(inq, acc_col, go_col_g)
            go_orig_g = arith.select(inq, prev, go_orig_g)
            go_orig_g1 = arith.select(inq, nxt, go_orig_g1)
            go_row_g = arith.select(inq, acc_row, go_row_g)
            found = arith.select(inq, I32(1), found)
            acc_row = acc_row + lrow
            acc_col = acc_col + lcol
        isreal = found == I32(1)
        mrel = base_m - go_col_g
        in_rebase = arith.select(isreal, go_orig_g + mrel, z)  # abs input row for local row 0
        rowbase_out = arith.select(isreal, go_row_g + mrel, z)  # row-64 output base
        real_end = arith.select(isreal, go_col_g + (go_orig_g1 - go_orig_g), base_m)  # real-row end
        in_end = arith.select(isreal, go_orig_g1, z)  # abs input row end of this group
        if pid == z:  # one WG writes the padded lens/offs outputs (num_records masks t>G)
            # Thread t holds group t's padded length and the offsets preceding it.
            # Recomputing the prefix here costs this one workgroup a second pass and
            # spares every other workgroup the four vector selects per group.
            cap_lr = z
            cap_lc = z
            cap_or = z
            cap_oc = z
            cap_ar = z
            cap_ac = z
            for g in range_constexpr(G):
                ln = go_vals[g + 1] - go_vals[g]
                lrow = (ln + I32(63)) & I32(-64)  # align up; & not // so this is one op, not a divide
                lcol = (ln + I32(127)) & I32(-128)
                atg = t == I32(g)
                cap_lr = arith.select(atg, lrow, cap_lr)
                cap_lc = arith.select(atg, lcol, cap_lc)
                cap_or = arith.select(atg, cap_ar, cap_or)  # offs before group g
                cap_oc = arith.select(atg, cap_ac, cap_oc)
                cap_ar = cap_ar + lrow
                cap_ac = cap_ac + lcol
            cap_or = arith.select(t == I32(G), cap_ar, cap_or)  # offs_row[G] = total padded
            cap_oc = arith.select(t == I32(G), cap_ac, cap_oc)
            lr_r = bo.create_buffer_resource(LR, max_size=False, num_records_bytes=I32(G * 8))
            gr_r = bo.create_buffer_resource(GR, max_size=False, num_records_bytes=I32((G + 1) * 8))
            lc_r = bo.create_buffer_resource(LC, max_size=False, num_records_bytes=I32(G * 8))
            gc_r = bo.create_buffer_resource(GC, max_size=False, num_records_bytes=I32((G + 1) * 8))
            bo.buffer_store(cap_lr, lr_r, 2 * t)
            bo.buffer_store(z, lr_r, 2 * t + I32(1))
            bo.buffer_store(cap_or, gr_r, 2 * t)
            bo.buffer_store(z, gr_r, 2 * t + I32(1))
            bo.buffer_store(cap_lc, lc_r, 2 * t)
            bo.buffer_store(z, lc_r, 2 * t + I32(1))
            bo.buffer_store(cap_oc, gc_r, 2 * t)
            bo.buffer_store(z, gc_r, 2 * t + I32(1))

        # Workgroups whose tile lies entirely in the ragged buffer's slack have nothing
        # to quantize. Without this branch they still ran the whole body -- the load
        # loop, LDS staging, both barriers, the amax reductions and the fp8 converts --
        # and were correct only because every address had been neutralised above, so the
        # stores dropped. Correct but not free: the grid covers the worst-case dropless
        # buffer, which at EP=8 is 8x the live rows, and quantizing the slack measured
        # 5.9x on an otherwise identical tile. isreal depends only on base_m, which is
        # derived from the block index, so the predicate is workgroup-uniform and the
        # barriers inside stay uniform with it.
        if isreal:
            # ---- load tile: remap TIGHT input row -> LDS, zero pad rows / OOB cols ----
            # Input band bounded to THIS group's real rows [in_rebase, in_end): rows past the group
            # HW-drop -> the hot load loop needs no per-vec4 (grow<real_end) select (which would make
            # every addr depend on the RE global load -> serialized).
            rx = make_row_band_resource(bo.extract_base_index(X), in_rebase, in_end, I32(N), 2)
            # vec8 (16B) loads: N%32==0 => each 8-col block is one side of the N-pad boundary, so a
            # single masked base redirect is exact.
            VPR8 = BKv // 8
            ITERS8 = BMv * BKv // 8 // NTHv
            for ls in range_constexpr(ITERS8):
                lin = t + I32(ls * NTHv)
                lr = lin // I32(VPR8)
                cv = (lin - lr * I32(VPR8)) * I32(8)
                pbase = lr * I32(PAD_L) + cv
                fcol = bkc * I32(BKv) + cv
                ioff = lr * I32(N) + fcol
                if LMASK:
                    ioff = (fcol < I32(N)).select(ioff, I32(_OOB))
                v = bo.buffer_load(rx, ioff, vec_width=8, dtype=BF)
                p = fx.add_offset(tile.ptr, fx.make_int_tuple(pbase))
                fx.make_view(p, fx.make_layout(8, 1)).store(Vec(v))
            _llvm.inline_asm(
                res=None,
                operands_=[],
                asm_string="s_waitcnt vmcnt(0) lgkmcnt(0)",
                constraints="",
                has_side_effects=True,
            )
            rocdl.s_barrier()
            half = t // I32(HALF)
            lt = t - half * I32(HALF)
            if half == z:
                # ROW half: (row, kb) = (lt//NKB, lt%NKB); bm rows x NKB K-blocks of 32.
                row = lt // I32(NKB)
                kb = lt - row * I32(NKB)
                loff = row * I32(PAD_L) + kb * I32(32)
                chunks = []
                for i in range_constexpr(8):
                    p = fx.add_offset(tile.ptr, fx.make_int_tuple(loff + I32(4 * i)))
                    chunks.append(Vec(fx.make_view(p, fx.make_layout(4, 1)).load()).to(F32))
                amax = F32(0.0)
                for i in range_constexpr(8):
                    a = fm.absf(chunks[i]).reduce("max")
                    amax = (amax > a).select(amax, a)
                grow = base_m + row
                row_ok = grow < real_end
                gcol0 = bkc * I32(BKv) + kb * I32(32)
                ep = _ep(amax, va, ep_sub)
                inv = F32(1.0) / fm.exp2(ep.to(F32))
                # Re-base Qr at this tile's output row so the i32 voffset spans only the tile
                # (base-0 row_out*N_pad overflows once M_pad_row*N_pad > 2^31).
                rqr = make_row_band_resource(
                    bo.extract_base_index(Qr), rowbase_out, I32(M_pad_row), I32(N_pad), 1
                )
                words = []
                for wi in range_constexpr(8):
                    qf = chunks[wi] * inv
                    word = I32(cvt(IRI, _sat(qf[0], sat_bnd), _sat(qf[1], sat_bnd), z, 0))
                    word = I32(cvt(IRI, _sat(qf[2], sat_bnd), _sat(qf[3], sat_bnd), word, 1))
                    words.append(word)
                # Coalesce 8 fp8 words (32 contiguous cols) into 2 vec4 (16B) stores.
                row_byte0 = row * I32(N_pad) + gcol0  # local row within the [rowbase_out, ...) band
                for v in range_constexpr(2):
                    off = row_ok.select(row_byte0 + I32(16 * v), I32(_OOB))
                    v4 = Vec.from_elements(words[4 * v : 4 * v + 4], fx.Int32)
                    bo.buffer_store(v4.ir_value(), rqr, off, cache_modifier=_CM, offset_is_bytes=True)
                kcol = bkc * I32(BKv // 32) + kb
                # Row scale byte matrix [M_pad_row, SCALEN_ROW]: same re-base at rowbase_out.
                rasp = make_row_band_resource(
                    bo.extract_base_index(ASp), rowbase_out, I32(M_pad_row), I32(SCALEN_ROW), 1
                )
                e8b = _e8_or_one(amax, ep)
                bo.buffer_store(
                    ArithValue(e8b & I32(255)).trunci(_T.i8),
                    rasp,
                    row * I32(SCALEN_ROW) + kcol,
                    mask=row_ok,
                    offset_is_bytes=True,
                    cache_modifier=_CM,
                )
            else:
                # COL half: (c, mblk) = (lt//NMB, lt%NMB); c = feature col, mblk = M-block of 32.
                c = lt // I32(NMB)
                mblk = lt - c * I32(NMB)
                base = fx.add_offset(tile.ptr, fx.make_int_tuple(c + I32(mblk * 32) * I32(PAD_L)))
                cv2 = Vec(fx.make_view(base, fx.make_layout(32, PAD_L)).load()).to(F32)
                ca = fm.absf(cv2).reduce("max")
                camax = (F32(0.0) > ca).select(F32(0.0), ca)
                cep = _ep(camax, va, ep_sub)
                cinv = F32(1.0) / fm.exp2(cep.to(F32))
                cq = cv2 * cinv
                cwords = []
                for wi in range_constexpr(8):
                    word = I32(cvt(IRI, _sat(cq[4 * wi + 0], sat_bnd), _sat(cq[4 * wi + 1], sat_bnd), z, 0))
                    word = I32(cvt(IRI, _sat(cq[4 * wi + 2], sat_bnd), _sat(cq[4 * wi + 3], sat_bnd), word, 1))
                    cwords.append(word)
                # stage the 8 contiguous col words as 2 vec4 LDS stores (c-major, bm M-bytes/K-col)
                csbase = c * I32(DWPC) + mblk * I32(8)
                for v in range_constexpr(2):
                    sp = fx.add_offset(ldsc.ptr, fx.make_int_tuple(csbase + I32(4 * v)))
                    fx.make_view(sp, fx.make_layout(4, 1)).store(
                        Vec.from_elements(cwords[4 * v : 4 * v + 4], fx.Int32)
                    )
                gc = bkc * I32(BKv) + c
                mcol = br * I32(BMv // 32) + mblk
                # Col scale byte matrix [N, SCALEN_COL], transposed re-base (base-0 overflows once
                # N*SCALEN_COL > 2^31).
                ce8b = _e8_or_one(camax, cep)
                catsp, csoff = _col_store_res(
                    COL_SCALE_BAND,
                    bo.extract_base_index(AtSp),
                    bkc * I32(BKv),
                    gc,
                    c,
                    I32(N),
                    I32(SCALEN_COL),
                    mcol,
                )
                bo.buffer_store(
                    ArithValue(ce8b & I32(255)).trunci(_T.i8),
                    catsp,
                    csoff,
                    offset_is_bytes=True,
                    cache_modifier=_CM,
                )
            _llvm.inline_asm(
                res=None, operands_=[], asm_string="s_waitcnt lgkmcnt(0)", constraints="", has_side_effects=True
            )
            rocdl.s_barrier()
            # Coalesced transposed col write from the LDS stage. AtQd is col-major [N, M_pad_col],
            # transposed re-base (base-0 gc*M_pad_col overflows once N*M_pad_col > 2^31).
            for it in range_constexpr(CW_ITERS_V):
                lo = (t + I32(it * NTHv)) * I32(4)
                cc = lo // I32(DWPC)
                dwi0 = lo - cc * I32(DWPC)
                rp = fx.add_offset(ldsc.ptr, fx.make_int_tuple(lo))
                v4 = Vec(fx.make_view(rp, fx.make_layout(4, 1)).load())
                gc = bkc * I32(BKv) + cc
                raqd, off = _col_store_res(
                    COL_DATA_BAND,
                    bo.extract_base_index(AtQd),
                    bkc * I32(BKv),
                    gc,
                    cc,
                    I32(N),
                    I32(M_pad_col),
                    base_m + dwi0 * I32(4),
                )
                bo.buffer_store(
                    v4.ir_value(),
                    raqd,
                    off,
                    cache_modifier=_CM,
                    offset_is_bytes=True,
                )

    @flyc.jit
    def launch(
        X: fx.Tensor,
        Qr: fx.Tensor,
        ASp: fx.Tensor,
        AtQd: fx.Tensor,
        AtSp: fx.Tensor,
        GO: fx.Tensor,
        GR: fx.Tensor,
        GC: fx.Tensor,
        LR: fx.Tensor,
        LC: fx.Tensor,
        stream: fx.Stream,
    ):
        # Single kernel: per-tile group metadata computed inline (no pad/meta prologue),
        # the pid==0 WG emits the padded lens/offs outputs (LR/GR/LC/GC).
        grid = NBM * NBK
        kern(X, Qr, ASp, AtQd, AtSp, GO, LR, GR, LC, GC).launch(
            grid=(grid, 1, 1), block=(NTHv, 1, 1), stream=stream
        )

    return launch
