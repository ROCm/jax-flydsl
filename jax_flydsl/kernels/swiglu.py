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
# Part of the Mega-MoE kernel family. No fork point is recorded for this file.
# It matches AMD-AGI/Primus-Turbo primus_turbo/flydsl/utils/swiglu_kernel.py
# (same kernel parameter names, constants and builder signatures), as an older
# version: upstream has since added activation and bias parameters. Upstream
# ROCm/FlyDSL has no counterpart (checked at 0.3.2).
#
# Modified for jax-flydsl: imports point at jax_flydsl.kernels, and the unused
# autotune entry points (_compiled_swiglu*) are removed.
###############################################################################

"""Mega-MoE SwiGLU epilogue kernels (FlyDSL): forward and backward."""

from __future__ import annotations


import flydsl.compiler as flyc
import flydsl.expr as fx
import flydsl.expr.math as fmath
from flydsl._mlir.dialects import vector as _vector
from jax_flydsl.kernels.buffer_ops import (
    _unwrap_value,
    buffer_load,
    buffer_store,
    create_buffer_resource,
)
from flydsl.expr.primitive import get_dyn_shared
from flydsl.expr.primitive import ptrtoint as _fly_ptrtoint

from jax_flydsl.kernels.prims import ld, st

ACTIVATION_CLAMP = 10.0

_VEC = 8
_WARP = 64
_POOL_BLOCK_M = 256  # pool-block granularity (fixed policy; matches symm_buffer.BLOCK_M)


def _clampv(x, lo, hi):
    return fx.arith.minimumf(fx.arith.maximumf(x, lo), hi)


def _make_swiglu(I: int, with_scale: bool, BM: int, grid_x: int, block_threads: int):
    two_I = 2 * I
    cols_per_block = _VEC * block_threads
    assert I % _VEC == 0, f"I={I} not divisible by vec width {_VEC}"

    partial_tail = I % cols_per_block != 0

    @flyc.kernel(known_block_size=[block_threads, 1, 1])
    def swiglu_kernel(ACC1: fx.Tensor, ACT: fx.Tensor, SCALE: fx.Tensor, NUM_TILE_BLOCKS: fx.Tensor):
        f32v = fx.T.vec(_VEC, fx.T.f32)
        bf16v = fx.T.vec(_VEC, fx.T.bf16)
        thread_index = fx.thread_idx.x
        block_index_x, block_index_y, _ = fx.block_idx
        col = block_index_y * fx.Int32(cols_per_block) + thread_index * fx.Int32(_VEC)

        acc_rsrc = create_buffer_resource(ACC1, max_size=True)
        act_rsrc = create_buffer_resource(ACT, max_size=True)
        scale_rsrc = create_buffer_resource(SCALE, max_size=True) if with_scale else None
        lo = fx.arith.constant_vector(-ACTIVATION_CLAMP, f32v)
        hi = fx.arith.constant_vector(ACTIVATION_CLAMP, f32v)
        one = fx.arith.constant_vector(1.0, f32v)
        neg1 = fx.arith.constant_vector(-1.0, f32v)

        def compute_row(m):
            # i32 offset: assumes M*two_I < 2^31 elements (holds for all EP pool sizes).
            row_base = m * fx.Int32(two_I)
            if not partial_tail or col < fx.Int32(I):
                gate = buffer_load(acc_rsrc, row_base + col, vec_width=_VEC, dtype=fx.T.bf16)
                up = buffer_load(acc_rsrc, row_base + fx.Int32(I) + col, vec_width=_VEC, dtype=fx.T.bf16)
                g = _clampv(fx.arith.extf(f32v, gate), lo, hi)
                u = _clampv(fx.arith.extf(f32v, up), lo, hi)
                denom = fx.arith.addf(one, fmath.exp(fx.arith.mulf(g, neg1)))
                act = fx.arith.mulf(fx.arith.divf(g, denom), u)
                if with_scale:
                    sc = buffer_load(scale_rsrc, m, vec_width=1, dtype=fx.T.f32)
                    act = fx.arith.mulf(act, _vector.broadcast(f32v, sc))
                buffer_store(fx.arith.trunc_f(bf16v, act), act_rsrc, m * fx.Int32(I) + col)

        # grid-stride over real pool rows only (NUM_TILE_BLOCKS * BM); unused tail skipped.
        m_real = buffer_load(
            create_buffer_resource(NUM_TILE_BLOCKS, max_size=True), 0, vec_width=1, dtype=fx.T.i32
        ) * fx.Int32(BM)
        m = block_index_x
        while m < m_real:
            compute_row(m)
            m = m + fx.Int32(grid_x)

    return swiglu_kernel


def _make_swiglu_bwd(
    I: int,
    with_scale: bool,
    BM: int,
    grid_x: int,
    block_threads: int,
    with_gate: bool,
    with_act_w: bool,
):
    two_I = 2 * I
    # Gate reduction folds all I columns per row; block spans multiple warps.
    if with_gate:
        assert block_threads % _WARP == 0, f"block_threads must be a multiple of {_WARP}, got {block_threads}"
    cols_per_block = _VEC * block_threads
    assert I % _VEC == 0, f"I={I} not divisible by vec width {_VEC}"
    # constexpr: ceil-tile columns; last tile is partial and needs lane guards.
    n_col_tiles = (I + cols_per_block - 1) // cols_per_block
    partial_tail = I % cols_per_block != 0
    n_warps = block_threads // _WARP

    @flyc.kernel(known_block_size=[block_threads, 1, 1])
    def swiglu_bwd_kernel(
        DACT: fx.Tensor,
        ACC1: fx.Tensor,
        DACC1: fx.Tensor,
        SCALE: fx.Tensor,
        NUM_TILE_BLOCKS: fx.Tensor,
        GRAD_GATE: fx.Tensor,
        ACT_W: fx.Tensor,
    ):
        f32v = fx.T.vec(_VEC, fx.T.f32)
        bf16v = fx.T.vec(_VEC, fx.T.bf16)
        thread_index = fx.thread_idx.x
        block_index_x, block_index_y, _ = fx.block_idx
        # LDS scratch for cross-warp gate reduction (one f32 slot per warp).
        lds_base = _unwrap_value(_fly_ptrtoint(get_dyn_shared())) if with_gate else None

        dact_rsrc = create_buffer_resource(DACT, max_size=True)
        acc_rsrc = create_buffer_resource(ACC1, max_size=True)
        dacc_rsrc = create_buffer_resource(DACC1, max_size=True)
        scale_rsrc = create_buffer_resource(SCALE, max_size=True) if with_scale else None
        grad_gate_rsrc = create_buffer_resource(GRAD_GATE, max_size=True) if with_gate else None
        act_w_rsrc = create_buffer_resource(ACT_W, max_size=True) if with_act_w else None
        lo = fx.arith.constant_vector(-ACTIVATION_CLAMP, f32v)
        hi = fx.arith.constant_vector(ACTIVATION_CLAMP, f32v)
        one = fx.arith.constant_vector(1.0, f32v)
        zero = fx.arith.constant_vector(0.0, f32v)
        neg1 = fx.arith.constant_vector(-1.0, f32v)

        def compute_tile(m, col, gate_parts=None, guard=False):
            row_base = m * fx.Int32(two_I)
            gate = fx.arith.extf(
                f32v, buffer_load(acc_rsrc, row_base + col, vec_width=_VEC, dtype=fx.T.bf16)
            )
            up = fx.arith.extf(
                f32v, buffer_load(acc_rsrc, row_base + fx.Int32(I) + col, vec_width=_VEC, dtype=fx.T.bf16)
            )
            d = fx.arith.extf(
                f32v, buffer_load(dact_rsrc, m * fx.Int32(I) + col, vec_width=_VEC, dtype=fx.T.bf16)
            )
            d_raw = d
            if with_scale:
                sc = buffer_load(scale_rsrc, m, vec_width=1, dtype=fx.T.f32)
                d = fx.arith.mulf(d, _vector.broadcast(f32v, sc))

            gc = _clampv(gate, lo, hi)
            uc = _clampv(up, lo, hi)
            sig = fx.arith.divf(one, fx.arith.addf(one, fmath.exp(fx.arith.mulf(gc, neg1))))
            s = fx.arith.mulf(gc, sig)
            duc = fx.arith.mulf(d, s)
            dsilu = fx.arith.mulf(sig, fx.arith.addf(one, fx.arith.mulf(gc, fx.arith.subf(one, sig))))
            dgc = fx.arith.mulf(fx.arith.mulf(d, uc), dsilu)
            mg = fx.arith.select(fx.arith.cmpf(fx.arith.CmpFPredicate.OEQ, gate, gc), one, zero)
            mu = fx.arith.select(fx.arith.cmpf(fx.arith.CmpFPredicate.OEQ, up, uc), one, zero)
            dgate = fx.arith.trunc_f(bf16v, fx.arith.mulf(dgc, mg))
            dup = fx.arith.trunc_f(bf16v, fx.arith.mulf(duc, mu))

            # fx predicate for the partial tail (None when the tile is fully in bounds).
            in_bounds = (col < fx.Int32(I)) if guard else None
            if not guard or in_bounds:
                # Padding rows write garbage dx here; upstream must zero Xpad to keep dW1 clean.
                buffer_store(dgate, dacc_rsrc, row_base + col)
                buffer_store(dup, dacc_rsrc, row_base + fx.Int32(I) + col)
                if with_act_w:
                    sc_w = buffer_load(scale_rsrc, m, vec_width=1, dtype=fx.T.f32)
                    act_w_v = fx.arith.mulf(fx.arith.mulf(s, uc), _vector.broadcast(f32v, sc_w))
                    buffer_store(fx.arith.trunc_f(bf16v, act_w_v), act_w_rsrc, m * fx.Int32(I) + col)

            if with_gate:
                contrib = fx.arith.mulf(d_raw, fx.arith.mulf(s, uc))
                if guard:
                    # OOB lanes read garbage; zero them so the row sum stays clean.
                    contrib = fx.arith.select(in_bounds, contrib, zero)
                gate_parts.append(
                    fx.arith.ArithValue(_vector.reduction(fx.T.f32, _vector.CombiningKind.ADD, contrib))
                )

        def compute_row(m):
            if with_gate:
                col0 = thread_index * fx.Int32(_VEC)
                gate_parts = []
                for ct in fx.range_constexpr(n_col_tiles):
                    guard = partial_tail and (ct == n_col_tiles - 1)
                    compute_tile(m, fx.Int32(ct * cols_per_block) + col0, gate_parts, guard=guard)
                partial = gate_parts[0]
                for p in gate_parts[1:]:
                    partial = partial.addf(p)
                # Butterfly warp reduce: every lane ends with its warp's sum.
                wave_off = 1
                while wave_off < 64:
                    partial = partial.addf(fx.arith.ArithValue(partial.shuffle_xor(wave_off, 64)))
                    wave_off = wave_off * 2
                # Each warp leader publishes its sum; thread 0 folds across warps.
                if thread_index % fx.Int32(_WARP) == fx.Int32(0):
                    st(lds_base, thread_index // fx.Int32(_WARP), partial, scope="workgroup", space=3)
                fx.gpu.barrier()
                if thread_index == fx.Int32(0):
                    total = fx.arith.ArithValue(
                        ld(lds_base, fx.Int32(0), scope="workgroup", space=3, dtype=fx.T.f32)
                    )
                    for w in range(1, n_warps):
                        total = total.addf(
                            fx.arith.ArithValue(
                                ld(lds_base, fx.Int32(w), scope="workgroup", space=3, dtype=fx.T.f32)
                            )
                        )
                    buffer_store(total, grad_gate_rsrc, m)
                # Guard LDS before next loop iteration overwrites it (WAR).
                fx.gpu.barrier()
            else:
                compute_tile(
                    m,
                    block_index_y * fx.Int32(cols_per_block) + thread_index * fx.Int32(_VEC),
                    guard=partial_tail,
                )

        # grid-stride over real pool rows only (NUM_TILE_BLOCKS * BM); skip the unused tail.
        m_real = buffer_load(
            create_buffer_resource(NUM_TILE_BLOCKS, max_size=True), 0, vec_width=1, dtype=fx.T.i32
        ) * fx.Int32(BM)
        m = block_index_x
        while m < m_real:
            compute_row(m)
            m = m + fx.Int32(grid_x)

    return swiglu_bwd_kernel


DEFAULT_GRID_X = 2048
DEFAULT_BLOCK_THREADS = 256


def compile_swiglu(
    I: int,
    with_scale: bool,
    BM: int = _POOL_BLOCK_M,
    grid_x: int = DEFAULT_GRID_X,
    block_threads: int = DEFAULT_BLOCK_THREADS,
):
    """Build a forward launcher: ``ACC1[M,2I] -> ACT[M,I]``, optionally row-scaled."""
    kernel = _make_swiglu(I, with_scale, BM, grid_x, block_threads)
    cols_per_block = _VEC * block_threads
    n_col_tiles = (I + cols_per_block - 1) // cols_per_block

    @flyc.jit
    def launch_swiglu(
        ACC1: fx.Tensor,
        ACT: fx.Tensor,
        SCALE: fx.Tensor,
        NUM_TILE_BLOCKS: fx.Tensor,
        stream: fx.Stream,
    ):
        kernel(ACC1, ACT, SCALE, NUM_TILE_BLOCKS).launch(
            grid=(grid_x, n_col_tiles, 1),
            block=(block_threads, 1, 1),
            stream=stream,
        )

    return launch_swiglu


def compile_swiglu_bwd(
    I: int,
    with_scale: bool,
    with_gate: bool,
    with_act_w: bool,
    BM: int = _POOL_BLOCK_M,
    grid_x: int = DEFAULT_GRID_X,
    block_threads: int = DEFAULT_BLOCK_THREADS,
):
    """Build a backward launcher: ``DACT[M,I], ACC1[M,2I] -> DACC1[M,2I]``.

    ``with_gate`` additionally reduces ``GRAD_GATE[M]``, the gradient of the
    per-row scale. ``with_act_w`` re-emits the forward output into ``ACT_W[M,I]``
    so a fused caller need not keep it live across the backward pass.
    """
    kernel = _make_swiglu_bwd(I, with_scale, BM, grid_x, block_threads, with_gate, with_act_w)
    cols_per_block = _VEC * block_threads
    n_col_tiles = (I + cols_per_block - 1) // cols_per_block
    # with_gate reduces every column of a row in one block, so it cannot also
    # split columns across grid.y.
    grid_y = 1 if with_gate else n_col_tiles
    smem = (block_threads // _WARP) * 4 if with_gate else 0

    @flyc.jit
    def launch_swiglu_bwd(
        DACT: fx.Tensor,
        ACC1: fx.Tensor,
        DACC1: fx.Tensor,
        SCALE: fx.Tensor,
        NUM_TILE_BLOCKS: fx.Tensor,
        GRAD_GATE: fx.Tensor,
        ACT_W: fx.Tensor,
        stream: fx.Stream,
    ):
        kernel(DACT, ACC1, DACC1, SCALE, NUM_TILE_BLOCKS, GRAD_GATE, ACT_W).launch(
            grid=(grid_x, grid_y, 1),
            block=(block_threads, 1, 1),
            stream=stream,
            smem=smem,
        )

    return launch_swiglu_bwd
