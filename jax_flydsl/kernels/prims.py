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
# (primus_turbo/flydsl/utils/prims.py) at ff4898e.
#
# Code no jax-flydsl op uses is removed.
# Local changes: imports point at jax_flydsl.kernels.
###############################################################################

from typing import Optional, Union

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import llvm
from flydsl.expr import arith, rocdl
from flydsl.expr.arith import _to_raw as _raw
from flydsl.expr.typing import T
from flydsl.expr.utils.arith import ArithValue

from jax_flydsl.kernels.buffer_ops import (
    buffer_load,
    create_llvm_ptr,
    get_element_ptr,
)


_ADDR_SPACES = {"global": 1, "gmem": 1, "lds": 3, "shared": 3, "smem": 3}
_ATOMIC_ORDERINGS = {
    "relaxed": llvm.AtomicOrdering.monotonic,
    "acquire": llvm.AtomicOrdering.acquire,
    "release": llvm.AtomicOrdering.release,
    "acq_rel": llvm.AtomicOrdering.acq_rel,
    "seq_cst": llvm.AtomicOrdering.seq_cst,
}


def _unwrap_scope(scope: Optional[str]) -> Optional[str]:
    if scope == "sys":
        return None
    return scope


def _unwrap_space(space: Union[int, str]) -> int:
    if isinstance(space, int):
        return space
    try:
        return _ADDR_SPACES[space]
    except KeyError:
        raise ValueError(f"bad space {space!r}; expected one of {sorted(_ADDR_SPACES)} or an int") from None


def _unwrap_order(order: Optional[str]) -> llvm.AtomicOrdering:
    if order is None:
        return llvm.AtomicOrdering.monotonic
    try:
        return _ATOMIC_ORDERINGS[order]
    except KeyError:
        raise ValueError(
            f"bad order {order!r}; expected None or one of {sorted(_ATOMIC_ORDERINGS)}"
        ) from None


def _as_value(v: Union[int, ArithValue]) -> ir.Value:
    # Coerce python int / ArithValue / raw ir value to a raw ir value (bare int -> i32; pass typed for i64).
    if isinstance(v, int):
        return std_arith.constant(fx.T.i32, v)
    return fx.as_ir_value(v)


def elem_ptr(
    base: Union[int, ArithValue],
    idx: Union[int, ArithValue],
    space: Union[int, str],
    elem_bytes: int = 4,
) -> ir.Value:
    ptr = create_llvm_ptr(base, _unwrap_space(space))
    idx_val = fx.as_ir_value(idx)
    if isinstance(idx_val.type, ir.IndexType):
        idx_val = std_arith.IndexCastOp(fx.T.i64, idx_val).result
    elif isinstance(idx_val.type, ir.IntegerType) and idx_val.type.width < 64:
        idx_val = std_arith.ExtSIOp(fx.T.i64, idx_val).result
    byte_off = std_arith.MulIOp(idx_val, std_arith.constant(fx.T.i64, elem_bytes)).result
    return get_element_ptr(ptr, byte_offset=byte_off, elem_type=fx.T.i8)


def ld(
    base: Union[int, ArithValue],
    offset: Union[int, ArithValue],
    *,
    scope: str = "agent",
    space: Union[int, str] = "global",
    order: str = "relaxed",
    dtype: Optional[object] = None,
) -> ArithValue:
    if dtype is None:
        dtype = fx.T.i32
    elif hasattr(dtype, "ir_type"):
        dtype = dtype.ir_type
    elem_bytes = dtype.width // 8
    ptr = elem_ptr(base, offset, space, elem_bytes)
    op = llvm.LoadOp(
        dtype,
        ptr,
        ordering=_unwrap_order(order),
        syncscope=_unwrap_scope(scope),
        alignment=elem_bytes,
    )
    return fx.arith.ArithValue(op.result, signed=True)


def st(
    base: Union[int, ArithValue],
    offset: Union[int, ArithValue],
    val: Union[int, ArithValue],
    *,
    scope: str = "agent",
    space: Union[int, str] = "global",
    order: str = "relaxed",
) -> None:
    val = _as_value(val)
    elem_bytes = val.type.width // 8
    ptr = elem_ptr(base, offset, space, elem_bytes)
    llvm.StoreOp(
        val, ptr, ordering=_unwrap_order(order), syncscope=_unwrap_scope(scope), alignment=elem_bytes
    )


# ── Scalar and index arithmetic ──────────────────────────────────────────────


def ceildiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def floordiv_pow2(a, b: int):
    """``a // b`` for a power-of-two ``b``, shifting past what ``floordivsi`` would lower to."""
    assert b > 0 and (b & (b - 1)) == 0
    return a >> (b.bit_length() - 1)


def _u32(v):
    return _raw(fx.Int32(v) if isinstance(v, int) else v)


def udiv(a, b):
    """``a // b`` for device values proven non-negative (tile ids, group tile counts).
    Python ``//`` on a device Int32 is arith.floordivsi (magic multiply plus a remainder and
    sign fixup); the unsigned form is far cheaper on the exposed grouped tile-decode chain."""
    return ArithValue(arith.divui(_u32(a), _u32(b)))


def umod(a, b):
    """``a % b`` for device values proven non-negative; see ``udiv``."""
    return ArithValue(arith.remui(_u32(a), _u32(b)))


def _as_index(v):
    # An extent may be a runtime value or a compile-time int; coerce both to an MLIR index.
    return arith.index(v) if isinstance(v, int) else arith.index_cast(T.index, v)


def _i64(v):
    # widen an i32 runtime value to i64 (avoids overflow in worst-case base offsets)
    return ArithValue(arith.extsi(T.i64, fx.as_ir_value(v)), signed=True)


# ── Wave and lane primitives ─────────────────────────────────────────────────

# gfx9 DPP controls: ROW_SHR|n shifts right by n within a 16-lane row; ROW_BCAST15/31 feed a
# row's last lane into following rows; QUAD_SWAP exchanges within a group of four.
_DPP_ROW_SHR = 0x110
_DPP_ROW_BCAST15 = 0x142
_DPP_ROW_BCAST31 = 0x143
_DPP_QUAD_SWAP1 = 0xB1  # quad_perm:[1,0,3,2] -- exchange with the neighbouring lane


def _res_of(op):
    """Unwrap an op builder's single result (some rocdl builders already return one)."""
    return op.result if hasattr(op, "result") else op


def _readfirstlane_i32(v):
    """Force a wave-uniform-in-value i32 into an SGPR via s_readfirstlane.

    A value the compiler's divergence analysis cannot prove uniform lands in VGPRs, and a
    buffer descriptor built from one puts every store behind a readfirstlane/saveexec
    waterfall. Pinning the value collapses the SRD to scalar regs and drops the waterfall."""
    return ArithValue(_res_of(rocdl.readfirstlane(res=_raw(v).type, src=_raw(v))))


def _dpp_add_i32(acc, ctrl, row_mask=0xF):
    """acc + DPP(acc, ctrl); masked-off and shifted-in lanes contribute 0."""
    raw = _raw(acc)
    r = rocdl.update_dpp(raw.type, _raw(fx.Int32(0)), raw, ctrl, row_mask, 0xF, True)
    return acc + ArithValue(_res_of(r))


def _wave_prefix_add_i32(v):
    """Wave64 inclusive add-scan of a per-lane i32 (lane l ends with the sum of 0..l). Six DPP
    steps replace the serial carry (bound_ctrl zeroes shifted-in lanes). Requires a full EXEC
    mask (kernel entry)."""
    for _sh in (1, 2, 4, 8):
        v = _dpp_add_i32(v, _DPP_ROW_SHR + _sh)
    v = _dpp_add_i32(v, _DPP_ROW_BCAST15, row_mask=0xA)
    return _dpp_add_i32(v, _DPP_ROW_BCAST31, row_mask=0xC)


def _readlane_i32(v, lane):
    """Broadcast one lane of a per-lane i32 into an SGPR; lane must be wave-uniform."""
    raw = _raw(v)
    return ArithValue(_res_of(rocdl.readlane(res=raw.type, src=raw, lane=lane)))


def _wave_count_le_i32(v, bound):
    """Number of lanes whose per-lane i32 is <= the wave-uniform bound. One ballot plus one
    s_bcnt1; on a monotone table this is the first lane above bound, an O(1) stand-in for a
    G-wide boundary compare chain."""
    m = _res_of(rocdl.ballot(res=ir.IntegerType.get_signless(64), pred=_raw(v <= bound)))
    n = _res_of(llvm.intr_ctpop(m))
    return ArithValue(arith.trunci(T.i32, n))


def _lane_load_i32(rsrc, idx):
    """One per-lane i32 gather from a buffer resource; out-of-range lanes read 0."""
    return ArithValue(buffer_load(rsrc, idx, vec_width=1, dtype=T.i32))


def _sload_i32(rsrc, idx):
    """One wave-uniform i32 read on the scalar path (``s_buffer_load`` into an SGPR). The value
    never enters the VGPR file, so a consumer waits on lgkmcnt and the read hits the scalar
    cache, not the g2s-evicted vL1D. (Raw intrinsic: buffer_load(is_scalar=) is not universal.)"""
    i32_t = ir.IntegerType.get_signless(32)
    rsrc_v4 = llvm.bitcast(
        ir.VectorType.get([4], i32_t), llvm.ptrtoint(ir.IntegerType.get_signless(128), _raw(fx.rocdl.get_buffer_rsrc(rsrc)))
    )
    args = [rsrc_v4, _raw(fx.Int32(idx * 4)), _raw(fx.Int32(0))]  # rsrc, byte offset, cache policy
    return ArithValue(llvm.call_intrinsic(i32_t, "llvm.amdgcn.s.buffer.load.i32", args, [], []))


# ── Synchronisation and LDS addressing ───────────────────────────────────────


def wait_lgkmcnt(n=0, memory=False):
    """Drain LDS/scalar traffic to at most ``n`` outstanding ops.

    ``memory`` clobbers memory as well, which is needed wherever the drain has to order
    against ops the asm blob does not name -- g2s copies are intrinsics, so a blob with no
    memory effect may be scheduled ahead of them. Leave it off when a wave only reads back
    what it alone wrote, so the drain is the whole of the ordering required.
    """
    llvm.inline_asm(
        res=None,
        operands_=[],
        asm_string=f"s_waitcnt lgkmcnt({n})",
        constraints="~{memory}" if memory else "",
        has_side_effects=True,
    )


def _lds_barrier(vmcnt=None):
    # Drain outstanding LDS writes (lgkmcnt) BEFORE the workgroup barrier, else
    # readers may observe stale LDS (a bare s_barrier doesn't wait on ds_write).
    # ``vmcnt`` also drains direct global-to-LDS copies, which lgkmcnt does not track:
    # repurposing an operand pool rather than refilling it has to wait on the
    # mainloop's last prefetch too. That form clobbers memory as well -- the g2s
    # copies are intrinsics, and an asm blob with no memory effect could schedule
    # ahead of them and count loads that have not been issued.
    wait = "lgkmcnt(0)" if vmcnt is None else f"vmcnt({vmcnt}) lgkmcnt(0)"
    llvm.inline_asm(
        res=None,
        operands_=[],
        asm_string=f"s_waitcnt {wait}\ns_barrier",
        constraints="" if vmcnt is None else "~{memory}",
        has_side_effects=True,
    )


def _inttoptr_lds(byte_addr):
    """Integer byte address -> !llvm.ptr<3> (LDS). Parsed per call: the type is
    bound to the current MLIRContext and cannot be cached across compiles."""
    return llvm.inttoptr(ir.Type.parse("!llvm.ptr<3>"), _raw(fx.Int64(byte_addr)))


def _lds_ptr_from_i32(addr_i32, byte_offset=0):
    """Build an LDS pointer (ptr<3>) from an i32 byte address + optional static offset."""
    ptr = _inttoptr_lds(ArithValue(addr_i32).extui(T.i64))
    if byte_offset != 0:
        ptr = get_element_ptr(ptr, static_byte_offset=byte_offset)
    return ptr
