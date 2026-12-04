###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE).
###############################################################################
#
# Forked into jax-flydsl from AMD-AGI/Primus-Turbo
# (primus_turbo/flydsl/grouped_gemm/grouped_gemm_mxfp8_glu_kernel.py).
#
# Only the forward GLU epilogue is taken. The dGLU epilogue alongside it in
# upstream also reduces grad_probs and is left for a later change.
#
# One device-side change: the input element type is a builder parameter instead
# of a hard-coded bf16, so fp16 networks load and stage l1 in their own type.
#
# Local changes on the host side:
#   * The torch entry points are dropped; jax_flydsl.ops owns allocation, the
#     stream and the compile cache through flydsl_call.
#   * The launcher closes over M_pad_row / M_pad_col / SCALEN_COL / grid rather
#     than taking them as launch arguments, matching how the quantizer's
#     launcher is built here.
#   * _GQD_* and grouped_qdual_grid are defined below. Upstream keeps them in
#     its quantizer module; this fork's quantizer autotunes bm/bk/nth per shape
#     instead, so importing them from there is not possible.
#
# Note for anyone diffing against upstream: as of d522ee0 the upstream file
# calls _decode_pid(pid, NBK, None, False) but imports the two-argument
# definition from its own quantizer, so neither builder can be traced there.
# This fork's _decode_pid takes (pid, nbk, nbm, swz), which is what the call
# site expects.
###############################################################################
"""MXFP8 grouped GLU + dual quantization epilogue (forward)."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr import math as fm
from jax_flydsl.kernels import buffer_ops as bo
from flydsl.expr.arith import ArithValue
from flydsl.expr.arith import _to_raw as _raw
from flydsl.expr.typing import T as _T
from flydsl.expr.typing import Vector as Vec

from jax_flydsl.kernels.gemm_helper import make_row_band_resource
from jax_flydsl.kernels.grouped_gemm.glu_epilogue_helper import (
    _glu_act,
    _glu_clamp,
)
from jax_flydsl.kernels.quantize.quantize_mxfp8 import (
    _CM,
    _OOB,
    _ceil128,
    _col_store_res,
    _decode_pid,
    _e8_or_one,
    _ep,
    _load_i32_at,
    _sat,
    fp8_params,
)

# Upstream's quantizer pins these; this fork's autotunes, so the epilogue keeps
# its own. The kernel asserts BMv * BKv == 16 * NTHv, which 64 * 128 == 16 * 512
# satisfies.
_GQD_BM, _GQD_BK, _GQD_NTH = 64, 128, 512


def grouped_qdual_grid(M_pad_col, N):
    """Workgroups for the epilogue at this M_pad_col. The host owns the tiling."""
    return (M_pad_col // _GQD_BM) * (_ceil128(N) // _GQD_BK)


def _compile_grouped_glu_qdual(
    N,
    G,
    M_pad_row,
    M_pad_col,
    out_fp8="e4m3",
    pad_extra=4,
    col_data_band=True,
    col_scale_band=True,
    activation="silu",
    clamp_limit=None,
    elt=None,
):
    """Compile grouped GLU dual quantization.

    ``elt`` is the input element type. Upstream fixes it to bf16; it is a
    parameter here because the MoE path also runs fp16 networks, and an fp16
    ``l1`` read through a bf16 load is silently wrong rather than an error.
    """
    SCALEN_COL = M_pad_col // 32
    GRID = grouped_qdual_grid(M_pad_col, N)
    elt = elt or fx.BFloat16
    va, ep_sub, sat_bnd, cvt = fp8_params(out_fp8)
    N_pad = ((N + 127) // 128) * 128
    assert N % 32 == 0
    BMv, BKv, NTHv = _GQD_BM, _GQD_BK, _GQD_NTH
    assert BMv * BKv == 16 * NTHv and 128 % BMv == 0 and BMv % 32 == 0 and BKv % 32 == 0
    HALF = NTHv // 2
    PAD_L = BKv + pad_extra
    LMASK = N_pad != N
    NBK = N_pad // BKv
    NKB = BKv // 32
    NMB = BMv // 32
    DWPC = BMv // 4
    LDSC_DW = BKv * BMv // 4
    CW_ITERS_V = LDSC_DW // 4 // NTHv
    assert DWPC % 4 == 0
    SCALEN_ROW = N_pad // 32
    COL_DATA_BAND = col_data_band
    COL_SCALE_BAND = col_scale_band
    XN = 2 * N

    @flyc.kernel(known_block_size=[NTHv, 1, 1])
    def kern(
        X: fx.Tensor,
        P: fx.Tensor,
        Qr: fx.Tensor,
        ASp: fx.Tensor,
        AtQd: fx.Tensor,
        AtSp: fx.Tensor,
        GO: fx.Tensor,
        m_pad_row: fx.Int32,
        m_pad_col: fx.Int32,
        scalen_col: fx.Int32,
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
        br, bkc = _decode_pid(pid, I32(NBK), None, False)
        base_m = br * I32(BMv)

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
        in_rebase = arith.select(isreal, go_orig_g + mrel, z)
        rowbase_out = arith.select(isreal, go_row_g + mrel, z)
        real_end = arith.select(isreal, go_col_g + (go_orig_g1 - go_orig_g), base_m)
        in_end = arith.select(isreal, go_orig_g1, z)

        # Tiles past the last real group are the ragged buffer's slack. isreal
        # depends only on the block index, so the branch is workgroup-uniform
        # and the barriers below stay uniform with it. Offsets are computed on
        # the host, so there is no pid==0 metadata write that has to stay outside.
        if isreal:
            rx = make_row_band_resource(bo.extract_base_index(X), in_rebase, in_end, I32(XN), 2)
            rp = bo.create_buffer_resource(P, max_size=False, num_records_bytes=go_vals[G] * I32(4))
            VPR8 = BKv // 8
            ITERS8 = BMv * BKv // 8 // NTHv
            for ls in range_constexpr(ITERS8):
                lin = t + I32(ls * NTHv)
                lr = lin // I32(VPR8)
                cv = (lin - lr * I32(VPR8)) * I32(8)
                pbase = lr * I32(PAD_L) + cv
                fcol = bkc * I32(BKv) + cv
                ioff = lr * I32(XN) + fcol
                uoff = ioff + I32(N)
                if LMASK:
                    valid_col = fcol < I32(N)
                    ioff = valid_col.select(ioff, I32(_OOB))
                    uoff = valid_col.select(uoff, I32(_OOB))
                v = bo.buffer_load(rx, ioff, vec_width=8, dtype=BF)
                uv = bo.buffer_load(rx, uoff, vec_width=8, dtype=BF)
                vf, uf = Vec(v).to(F32), Vec(uv).to(F32)
                prob = F32(bo.buffer_load(rp, in_rebase + lr, vec_width=1, dtype=_T.f32))
                vals = []
                for i in range_constexpr(8):
                    gc, uc, _, _ = _glu_clamp(vf[i], uf[i], clamp_limit)
                    if const_expr(activation == "silu"):
                        neg_log2e = gc * F32(-1.4426950408889634)
                        ex = F32(rocdl.exp2(_T.f32, _raw(neg_log2e)))
                        denom = F32(1.0) + ex
                        gate = F32(arith.divf(_raw(gc), _raw(denom)))
                    else:
                        gate = _glu_act(gc, activation)
                    val = F32(arith.mulf(arith.mulf(_raw(gate), _raw(uc)), _raw(prob)))
                    vals.append(val.to(elt))
                v = Vec.from_elements(vals, elt).ir_value()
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
                rqr = make_row_band_resource(bo.extract_base_index(Qr), rowbase_out, m_pad_row, I32(N_pad), 1)
                words = []
                for wi in range_constexpr(8):
                    qf = chunks[wi] * inv
                    word = I32(cvt(IRI, _sat(qf[0], sat_bnd), _sat(qf[1], sat_bnd), z, 0))
                    word = I32(cvt(IRI, _sat(qf[2], sat_bnd), _sat(qf[3], sat_bnd), word, 1))
                    words.append(word)
                row_byte0 = row * I32(N_pad) + gcol0
                for v in range_constexpr(2):
                    off = row_ok.select(row_byte0 + I32(16 * v), I32(_OOB))
                    v4 = Vec.from_elements(words[4 * v : 4 * v + 4], fx.Int32)
                    bo.buffer_store(v4.ir_value(), rqr, off, cache_modifier=_CM, offset_is_bytes=True)
                kcol = bkc * I32(BKv // 32) + kb
                rasp = make_row_band_resource(
                    bo.extract_base_index(ASp), rowbase_out, m_pad_row, I32(SCALEN_ROW), 1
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
                csbase = c * I32(DWPC) + mblk * I32(8)
                for v in range_constexpr(2):
                    sp = fx.add_offset(ldsc.ptr, fx.make_int_tuple(csbase + I32(4 * v)))
                    fx.make_view(sp, fx.make_layout(4, 1)).store(
                        Vec.from_elements(cwords[4 * v : 4 * v + 4], fx.Int32)
                    )
                gc = bkc * I32(BKv) + c
                mcol = br * I32(BMv // 32) + mblk
                ce8b = _e8_or_one(camax, cep)
                catsp, csoff = _col_store_res(
                    COL_SCALE_BAND,
                    bo.extract_base_index(AtSp),
                    bkc * I32(BKv),
                    gc,
                    c,
                    I32(N),
                    scalen_col,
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
                    m_pad_col,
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
        P: fx.Tensor,
        Qr: fx.Tensor,
        ASp: fx.Tensor,
        AtQd: fx.Tensor,
        AtSp: fx.Tensor,
        GO: fx.Tensor,
        stream: fx.Stream,
    ):
        # Extents are build-time constants here rather than launch arguments:
        # flydsl_call passes buffers only, and the op already specialises the
        # launcher per shape, so there is nothing to gain from keeping them
        # dynamic and the kernel gets them folded.
        kern(
            X, P, Qr, ASp, AtQd, AtSp, GO,
            fx.Int32(M_pad_row), fx.Int32(M_pad_col), fx.Int32(SCALEN_COL),
        ).launch(grid=(GRID, 1, 1), block=(NTHv, 1, 1), stream=stream)

    return launch
