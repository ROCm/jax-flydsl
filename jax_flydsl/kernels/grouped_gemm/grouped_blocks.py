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
# (primus_turbo/flydsl/grouped_gemm/gemm_fp8_grouped_kernel.py, since renamed
# grouped_gemm_fp8_kernel.py). Upstream
# ROCm/FlyDSL does not ship this kernel at all.
#
# Local changes: this is a partial extraction. grouped_gemm_mxfp8.py needs
# only the tile-index swizzles and the group-offset load out of that 3.5k-line
# module, and the rest of it is a second (non-MX, per-tensor fp8) GEMM we do not
# wrap -- so the five functions below are copied verbatim instead of vendoring
# the whole file and its dependency surface. They are pure trace-time index
# arithmetic with no torch in the originals, so nothing needed rewriting.
###############################################################################

"""Tile-index swizzles and group-offset loads shared by the grouped GEMMs."""

import flydsl.expr as fx
from flydsl.expr import arith, const_expr
from flydsl.expr.typing import Vector as Vec

from jax_flydsl.kernels.gemm_helper import ceildiv


def _load_i32(div, idx):
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
    reg = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Int32)
    fx.copy(atom, fx.slice(div, (None, fx.Int32(idx))), reg)
    return Vec(fx.memref_load_vec(reg))[0]


def _load_go(div, idx):
    """Read group_offs[idx] from an i32-view of the int64 [G+1] tensor. The dispatch
    passes group_offs.view(int32) (free reinterpret), so element idx's low 32 bits live
    at i32 index 2*idx; token offsets are < 2^31 so the high word is 0."""
    return _load_i32(div, idx * 2)


def _band_block_mn(pid, num_pid_m, n_blocks, GM, GN):
    """2D super-block (band) tile swizzle for the wgrad per-group grid (port of
    dense TN _tn_block_mn). N split into width-GN bands, GROUP_M (GM) inside each →
    A reused GN×, B reused GM× → working set (GM·A_slab + GN·B_slab) stays L2-
    resident. Plain Python (trace-time), bijection over num_pid_m*n_blocks tiles.
    pid=local within-group tile id (runtime); num_pid_m/n_blocks/GM/GN compile-time."""
    band_tiles = num_pid_m * GN
    band = pid // band_tiles
    pid_in_band = pid % band_tiles
    band_n0 = band * GN
    rem_n = fx.Int32(n_blocks) - band_n0
    band_w = arith.select(rem_n < fx.Int32(GN), rem_n, fx.Int32(GN))
    nig = fx.Int32(GM) * band_w
    gid = pid_in_band // nig
    pig = pid_in_band % nig
    fpm = gid * fx.Int32(GM)
    rem_m = fx.Int32(num_pid_m) - fpm
    gsm = arith.select(rem_m < fx.Int32(GM), rem_m, fx.Int32(GM))
    return fpm + (pig % gsm), band_n0 + (pig // gsm)


def _grouped_block_mn(local, m_start, m_end, n_blocks, block_m_size, group_m, group_n):
    """Map a within-group linear tile index ``local`` to (block_m, block_n) under the
    L2-reuse tile swizzle: group_n band (2D super-block) -> group_m 1D super-block ->
    row-major. The per-group runtime guards (bpr_g>group_m / n_blocks>group_n)
    degenerate to row-major for small/skewed groups so they can never corrupt tiny
    groups (skew-safe). Shared by the fwd (NT) and dgrad (NN) kernels, persistent and
    non-persistent. group_m/group_n are per-shape autotuned (the small-K L2 lever)."""
    lm_r = local // n_blocks
    bn_r = local % n_blocks
    if const_expr(group_n > 0 and group_m > 0):
        bpr_g = ceildiv(m_end - m_start, block_m_size)
        bm_b, bn_b = _band_block_mn(local, bpr_g, n_blocks, group_m, group_n)
        use_band = (bpr_g > fx.Int32(group_m)) & (fx.Int32(n_blocks) > fx.Int32(group_n))
        return arith.select(use_band, bm_b, lm_r), arith.select(use_band, bn_b, bn_r)
    elif const_expr(group_m > 0):
        GM_c = fx.Int32(group_m)
        bpr_g = ceildiv(m_end - m_start, block_m_size)
        npg = GM_c * n_blocks
        grp = local // npg
        first_m = grp * GM_c
        rem_m = bpr_g - first_m
        gsize_m = arith.select(rem_m < GM_c, rem_m, GM_c)
        in_grp = local % npg
        lm_g = first_m + (in_grp % gsize_m)
        bn_g = in_grp // gsize_m
        use_gm = bpr_g > GM_c
        return arith.select(use_gm, lm_g, lm_r), arith.select(use_gm, bn_g, bn_r)
    return lm_r, bn_r


def _wgrad_block_mn(idx, G, TILES_PER_GROUP, N_BLOCKS_M, N_BLOCKS_N, group_m, group_n, interleave):
    """idx -> (group_idx, block_m, block_n) for the wgrad output grid. interleave=True
    (masked one-tile/WG): band-cyclic group interleave (one group_m M-band per group ->
    skew load-balance, group_m B-stripe L2 reuse kept; one-M-row fallback when group_m
    doesn't tile N_BLOCKS_M). interleave=False (persist strided): group_n band / group_m
    cluster / row-major."""
    if const_expr(interleave and group_m > 0 and N_BLOCKS_M > group_m and N_BLOCKS_M % group_m == 0):
        BAND = const_expr(group_m * N_BLOCKS_N)
        bg = idx // BAND
        in_band = idx % BAND
        return bg % G, (bg // G) * group_m + (in_band % group_m), in_band // group_m
    if const_expr(interleave):
        cl = idx // N_BLOCKS_N
        return cl % G, cl // G, idx % N_BLOCKS_N
    group_idx = idx // TILES_PER_GROUP
    local = idx % TILES_PER_GROUP
    if const_expr(group_n > 0 and group_m > 0 and N_BLOCKS_N > group_n):
        block_m, block_n = _band_block_mn(local, N_BLOCKS_M, N_BLOCKS_N, group_m, group_n)
    elif const_expr(group_m > 0 and N_BLOCKS_M > group_m):
        GM_c = fx.Int32(group_m)
        npg = group_m * N_BLOCKS_N
        first_m = (local // npg) * GM_c
        rem_m = fx.Int32(N_BLOCKS_M) - first_m
        gsize_m = arith.select(rem_m < GM_c, rem_m, GM_c)
        in_grp = local % npg
        block_m = first_m + (in_grp % gsize_m)
        block_n = in_grp // gsize_m
    else:
        block_m = local // N_BLOCKS_N
        block_n = local % N_BLOCKS_N
    return group_idx, block_m, block_n
