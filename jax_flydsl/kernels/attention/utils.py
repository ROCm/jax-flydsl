# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
# Modified for jax-flydsl (see jax_flydsl/THIRD_PARTY_NOTICES.md): unused code and the re-exports of the removed mem_ops module removed.

import flydsl.expr as fx


def pow2_shift(value: int) -> int:
    assert value > 0 and (value & (value - 1)) == 0
    return value.bit_length() - 1


def is_pow2(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def ssel(pred, a, b):
    """``pred ? a : b`` as an ``fx.Int32``.

    ``pred`` may be an ``fx.Boolean`` (what a comparison returns), a raw i1
    ``ir.Value``, or an ``ArithValue``. Operands are *not* coerced: pass i32.
    An ``fx.Index`` gets a 64-bit unsigned select, a silent bug wherever the
    value can be negative.
    """
    return fx.Int32(fx.Boolean(pred).select(a, b))


def smin(a, b):
    """Signed minimum of two i32 values. Same operand contract as `ssel`."""
    return ssel((a < b), a, b)


def smax(a, b):
    """Signed maximum of two i32 values. See `smin`."""
    return ssel((a > b), a, b)


def sdiv_rd_pow2(value, divisor: int):
    """``floor(value / divisor)`` for a *signed* i32 and a power-of-two divisor.

    The signed counterpart to ``udiv_pow2``: an arithmetic right shift rounds
    toward negative infinity, which a floor division needs and ``divsi``'s
    truncation does not give on negative input.
    """
    assert is_pow2(divisor), f"sdiv_rd_pow2 needs a power-of-two divisor, got {divisor}"
    return fx.Int32(value) >> fx.Int32(pow2_shift(divisor))


