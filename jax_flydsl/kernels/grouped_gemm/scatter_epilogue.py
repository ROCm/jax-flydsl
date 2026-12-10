# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The jax-flydsl Authors.
"""Row-scatter epilogue for the grouped bf16 GEMMs (nn and nt).

Besides (or instead of) storing its output tile ``C``, a grouped GEMM with this epilogue writes every row ``r`` whose
``dst_row[r]`` is in ``[0, Q)`` to the ``[Q, N]`` buffer ``dst``::

    dst[dst_row[r]] = bf16(f32(bf16(C[r])) * row_scale[r] + 0.0)

The value is the row of ``C`` as the plain kernel stores it (rounded to bf16 first), scaled in float32, and rounded
once more. Adding ``+0.0`` turns a ``-0.0`` into ``+0.0``: that is what an XLA gather-sum of the same row gives,
since it adds the zero fill of the other ``K - 1 >= 1`` slots. Without ``row_scale`` the value is the stored C row
itself (apart from that signed zero). Rows with ``dst_row[r]`` outside ``[0, Q)`` are not scattered. The caller keeps
``dst_row`` injective over its in-range entries, so each destination row has a single writer and the result does not
depend on the tile schedule.

``store_c`` picks which rows of ``C`` are still stored: ``"all"``, ``"unscattered"`` (only rows that are not
scattered) or ``"none"``.

The store keeps the tile's MFMA layout: per 16x16 accumulator a lane holds 4 consecutive rows of one column, and one
wave stores a 64-row run of the tile per M half (rows ``half * BLOCK_M / 2 + wave_m * 64 + [0, 64)``). Lane ``l``
loads ``dst_row`` and ``row_scale`` of the run's row ``l`` at the tile's first store, and each store row takes its value
from the owning lane with ``ds_bpermute``: four registers instead of one per stored row. The NN store pairs columns
across neighbouring lanes (one DPP swap) so C and the scatter both go out as dwords.
"""

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl.expr import arith, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from jax_flydsl.kernels.buffer_ops import buffer_load, buffer_store, create_buffer_resource_from_addr
from jax_flydsl.kernels.gemm_helper import StoreCBf16, _pack_out_pair, make_row_band_resource
from jax_flydsl.kernels.prims import _DPP_QUAD_SWAP1, _i64, _readfirstlane_i32, _res_of

STORE_C_MODES = ("all", "unscattered", "none")

# Rows one wave stores per M half: 4 MFMA row tiles of 16.
WAVE_ROWS = 64


def _bpermute_i32(value, src_lane):
    """``value`` of lane ``src_lane`` (any lane, per-lane index) through the LDS crossbar."""
    i32 = ir.IntegerType.get_signless(32)
    raw = rocdl.ds_bpermute(i32, fx.Int32(src_lane * 4).ir_value(), fx.Int32(value).ir_value())
    return fx.Int32(_res_of(raw))


def _dpp_swap_f32(value):
    """``value`` of the neighbouring lane (lane ^ 1)."""
    raw = fx.Float32(value).ir_value()
    return fx.Float32(_res_of(rocdl.update_dpp(raw.type, raw, raw, _DPP_QUAD_SWAP1, 0xF, 0xF, False)))


def _column_pairs(vals, odd):
    """A lane's 4 rows of one column -> 2 (column c, column c + 1) pairs of the same row, swapping with lane ^ 1:
    even lanes keep rows 0 and 1 (their partner holds column c + 1), odd lanes rows 2 and 3 (partner holds c - 1)."""
    pairs = []
    for k in range_constexpr(2):
        recv = _dpp_swap_f32(arith.select(odd, vals[k], vals[k + 2]))
        keep = fx.Float32(arith.select(odd, vals[k + 2], vals[k]))
        pairs.append((fx.Float32(arith.select(odd, recv, keep)), fx.Float32(arith.select(odd, keep, recv))))
    return pairs


class ScatterRowsStoreBf16(StoreCBf16):
    """``StoreCBf16`` whose band stores also scatter rows to ``dst`` (see the module docstring).

    Only the band stores (``store_band16``, ``store_band_pair16``) scatter; the other ``StoreCBf16`` paths raise.

    Args:
        C, c_rows, c_cols, out_ty: as for ``StoreCBf16``; ``C`` is rebased onto this tile's first row and ``c_rows`` is
            the tile's row count.
        cache_modifier: must be 0.
        dst_addr: i64 base address of ``dst`` [n_dst_rows, c_cols] bf16.
        n_dst_rows: rows of ``dst`` (static); ``n_dst_rows * c_cols * 2`` must stay below 2**31.
        index_addr: i64 address of this tile's first ``dst_row`` entry (int32).
        scale_addr: i64 address of this tile's first ``row_scale`` entry (float32), or None for no scale.
        half_rows: rows of one M half of the tile (BLOCK_M // 2).
        store_c: one of ``STORE_C_MODES``.
    """

    def __init__(
        self,
        C,
        c_rows,
        c_cols,
        out_ty,
        cache_modifier=0,
        *,
        dst_addr,
        n_dst_rows,
        index_addr,
        scale_addr,
        half_rows,
        store_c,
    ):
        if cache_modifier:
            raise ValueError("the scatter epilogue does not take a cache modifier")
        if out_ty is not fx.BFloat16:
            raise ValueError("the scatter epilogue stores bf16 only")
        if store_c not in STORE_C_MODES:
            raise ValueError(f"store_c must be one of {STORE_C_MODES}, got {store_c!r}")
        if not isinstance(c_cols, int):
            raise ValueError("the scatter epilogue needs a static column count")
        if n_dst_rows * c_cols * 2 >= 0x7FFFFFFF:
            raise ValueError(f"dst [{n_dst_rows}, {c_cols}] bf16 does not fit a 31-bit byte offset")
        super().__init__(C, c_rows, c_cols, out_ty)
        self.store_c_mode = store_c
        self.has_scale = scale_addr is not None
        self.n_dst_rows = n_dst_rows
        self.dst_row_bytes = c_cols * 2
        self.dst_rsrc = create_buffer_resource_from_addr(
            _readfirstlane_i32(dst_addr), num_records_bytes=n_dst_rows * c_cols * 2
        )
        # The tile's slice of the per-row tables; rows past the tile read out of bounds and are masked below anyway.
        n_bytes = _i64(c_rows) * fx.Int64(4)
        self._idx_rsrc = create_buffer_resource_from_addr(_readfirstlane_i32(index_addr), num_records_bytes=n_bytes)
        self._scale_rsrc = (
            create_buffer_resource_from_addr(_readfirstlane_i32(scale_addr), num_records_bytes=n_bytes)
            if self.has_scale
            else None
        )
        self._c_rows_rt = c_rows
        self._half_rows = half_rows
        # Loaded at the first store, not here: held across the MMA loop the registers push the tile past its
        # 256 VGPRs (a spill).
        self.dst_rows, self.scales = [], []
        self._half = 0

    def store(self, c_frag, base_row, base_col):
        raise NotImplementedError("the scatter epilogue only implements the band stores")

    def store_trans16(self, c_frag, group_idx, base_m, base_n, out_m, out_n, mask_m=False):
        raise NotImplementedError("the scatter epilogue only implements the band stores")

    def _load_tables(self):
        """Lane l loads dst_row and row_scale of row l of this wave's 64-row run in each M half."""
        wave_m = fx.thread_idx.x // 64 // 4
        for h in range_constexpr(2):
            row = fx.Int32(h * self._half_rows) + wave_m * WAVE_ROWS + self.lane_id
            valid = row < self._c_rows_rt
            drow = fx.Int32(buffer_load(self._idx_rsrc, row, vec_width=1, dtype=T.i32, mask=valid))
            self.dst_rows.append(fx.Int32(arith.select(valid, drow, fx.Int32(-1))))
            if self.has_scale:
                scale = fx.Float32(buffer_load(self._scale_rsrc, row, vec_width=1, dtype=T.f32, mask=valid))
                self.scales.append(scale.bitcast(fx.Int32))

    def _row_tables(self, n_tiles_a):
        """Per (row tile, row) of this lane: (dst row, f32 scale or None), taken from the lanes that loaded them."""
        if n_tiles_a * 16 != WAVE_ROWS:
            raise ValueError(f"the scatter epilogue expects {WAVE_ROWS} rows per wave and half, got {n_tiles_a * 16}")
        h = self._half
        if not self.dst_rows:
            self._load_tables()
        if h > 1:
            raise ValueError("the scatter epilogue stores two M halves per tile")
        self._half += 1
        rows = {}
        for ti in range_constexpr(n_tiles_a):
            for r in range_constexpr(4):
                src = fx.Int32(ti * 16 + r) + (self.lane_id // 16) * 4
                drow = _bpermute_i32(self.dst_rows[h], src)
                scale = _bpermute_i32(self.scales[h], src).bitcast(fx.Float32) if self.has_scale else None
                rows[ti, r] = (drow, scale)
        return rows

    def _scattered(self, acc, scale):
        """f32(bf16(acc)) times the row scale, plus 0.0, as f32 (rounded to bf16 by the caller)."""
        v = acc.to(fx.BFloat16).to(fx.Float32)
        if scale is not None:
            v = v * scale
        return v + fx.Float32(0.0)

    def _c_mask(self, drow, col_ok):
        if self.store_c_mode != "unscattered":
            return col_ok
        below = drow < fx.Int32(0)
        keep = arith.select(below, below, drow >= fx.Int32(self.n_dst_rows))  # or: arith.ori is the raw builder
        return keep if col_ok is None else arith.andi(keep, col_ok)

    def _dst_mask(self, drow, col_ok):
        # The ops map out-of-range entries to -1; the upper bound also keeps a stray row from wrapping the i32 offset.
        live = arith.andi(drow >= fx.Int32(0), drow < fx.Int32(self.n_dst_rows))
        return live if col_ok is None else arith.andi(live, col_ok)

    def store_band16(self, c_frags, base_row, base_col, col_step, n_tiles_a, n_tiles_b, row_bound, mask_n=False):
        """The plain NN epilogue's band store, in dword column pairs: neighbouring lanes swap half their rows with one
        DPP, so a lane stores rows (0, 1) of columns (c, c + 1) or rows (2, 3) of columns (c - 1, c), which halves the
        store instructions for C and for the scatter alike."""
        rows = self._row_tables(n_tiles_a)
        rsrc = make_row_band_resource(self.c_base, base_row, row_bound, self.c_cols, 2)
        lane_col = self.lane_id % 16
        parity = lane_col % 2
        odd = parity == 1
        pair_col = lane_col - parity
        col_ok = [
            [
                (base_col + q * col_step + j * 16 + pair_col < self.c_cols) if mask_n else None
                for j in range_constexpr(n_tiles_b)
            ]
            for q in range(len(c_frags))
        ]
        row_bytes = self.c_cols * 2
        base_off = ((self.lane_id // 16) * 4 + parity * 2) * row_bytes + (base_col + pair_col) * 2
        dst_col = (base_col + pair_col) * 2
        for ti in range_constexpr(n_tiles_a):
            # This lane's two stored rows: k for even lanes, k + 2 for odd ones.
            drows = [fx.Int32(arith.select(odd, rows[ti, k + 2][0], rows[ti, k][0])) for k in range_constexpr(2)]
            dst_offs = [d * self.dst_row_bytes + dst_col for d in drows]
            for q in range_constexpr(len(c_frags)):
                for j in range_constexpr(n_tiles_b):
                    acc = Vec(c_frags[q][ti * n_tiles_b + j])
                    vals = [acc[r] for r in range_constexpr(4)]
                    scattered = [self._scattered(vals[r], rows[ti, r][1]) for r in range_constexpr(4)]
                    imm = q * col_step * 2 + j * 32
                    c_pairs = _column_pairs(vals, odd)
                    d_pairs = _column_pairs(scattered, odd)
                    for k in range_constexpr(2):
                        if self.store_c_mode != "none":
                            buffer_store(
                                Vec.from_elements([_pack_out_pair(*c_pairs[k], self.out_ty)], fx.Int32).bitcast(
                                    self.out_ty
                                ),
                                rsrc,
                                base_off + (ti * 16 + k) * row_bytes + imm,
                                mask=self._c_mask(drows[k], col_ok[q][j]),
                                offset_is_bytes=True,
                            )
                        buffer_store(
                            Vec.from_elements([_pack_out_pair(*d_pairs[k], self.out_ty)], fx.Int32).bitcast(
                                self.out_ty
                            ),
                            self.dst_rsrc,
                            dst_offs[k] + imm,
                            mask=self._dst_mask(drows[k], col_ok[q][j]),
                            offset_is_bytes=True,
                        )

    def store_band_pair16(self, frag_even, frag_odd, base_row, base_col, n_tiles_b, mask_cols=True):
        n_tiles_a = len(frag_even) // n_tiles_b
        rows = self._row_tables(n_tiles_a)
        rsrc = make_row_band_resource(self.c_base, base_row, self.c_rows, self.c_cols, 2)
        lane_col = self.lane_id % 16
        row_bytes = self.c_cols * 2
        col_ok = [
            (base_col + (j * 16 + lane_col) * 2 < self.c_cols) if mask_cols else None
            for j in range_constexpr(n_tiles_b)
        ]
        base_off = ((self.lane_id // 16) * 4) * row_bytes + (base_col + lane_col * 2) * 2
        dst_col = (base_col + lane_col * 2) * 2
        for ti in range_constexpr(n_tiles_a):
            for r in range_constexpr(4):
                drow, scale = rows[ti, r]
                off = base_off + (ti * 16 + r) * row_bytes
                dst_off = drow * self.dst_row_bytes + dst_col
                for j in range_constexpr(n_tiles_b):
                    t = ti * n_tiles_b + j
                    even, odd = Vec(frag_even[t])[r], Vec(frag_odd[t])[r]
                    if self.store_c_mode != "none":
                        packed = _pack_out_pair(even, odd, self.out_ty)
                        buffer_store(
                            Vec.from_elements([packed], fx.Int32).bitcast(self.out_ty),
                            rsrc,
                            off + j * 64,
                            mask=self._c_mask(drow, col_ok[j]),
                            offset_is_bytes=True,
                        )
                    packed = _pack_out_pair(self._scattered(even, scale), self._scattered(odd, scale), self.out_ty)
                    buffer_store(
                        Vec.from_elements([packed], fx.Int32).bitcast(self.out_ty),
                        self.dst_rsrc,
                        dst_off + j * 64,
                        mask=self._dst_mask(drow, col_ok[j]),
                        offset_is_bytes=True,
                    )
