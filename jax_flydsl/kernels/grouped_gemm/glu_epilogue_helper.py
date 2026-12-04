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
# (primus_turbo/flydsl/utils/gemm_epilogue_helper.py), which is a 2200-line
# module of epilogue store classes. Only the GLU value helpers the MXFP8 GLU
# quant epilogue calls are taken; the StoreC* epilogue classes around them are
# torch-side machinery jax-flydsl has no use for.
#
# ``_glu_act_grad`` is deliberately absent: it serves the dGLU (backward)
# epilogue, which is not vendored yet.
###############################################################################
"""GLU value helpers for the MXFP8 GLU quantization epilogue."""

import math as host_math

import flydsl.expr as fx
from flydsl.expr import arith, rocdl
from flydsl.expr.arith import _to_raw as _raw
from flydsl.expr.typing import T

LOG2E = host_math.log2(host_math.e)  # folds a natural exp into exp2

SUPPORTED_ACTIVATIONS = ("silu", "gelu")
_GELU_A = 0.7978845608028654
_GELU_B = 0.044715
_GELU_A2 = 2.0 * _GELU_A


def _sigmoid_rcp(x):
    """``sigmoid(x)`` via exp2 and the raw hardware reciprocal.

    Spelled to match ``primus_turbo.triton.utils.silu._sigmoid_rcp`` operation
    for operation, so a fused FlyDSL epilogue and the Triton one it replaces
    agree to the last bit. Every IEEE-exact form of ``1/(1+exp(-x))`` costs
    several times the VALU ops, and skipping the Newton fixup leaves
    ``v_rcp_f32`` at ~1 ulp -- orders below bf16's 8-bit mantissa.
    """
    d = fx.Float32(1.0) + fx.Float32(rocdl.exp2(T.f32, _raw(x * fx.Float32(-LOG2E))))
    return fx.Float32(rocdl.rcp(T.f32, _raw(d)))


def _glu_act(x, activation: str):
    """The gate ``f(x)`` of a GLU, on one fp32 register value."""
    if activation == "silu":
        return x * _sigmoid_rcp(x)
    xx = x * x
    u = x * fx.Float32(_GELU_A2) * (fx.Float32(1.0) + xx * fx.Float32(_GELU_B))
    return x * _sigmoid_rcp(u)


def _glu_clamp(g, u, clamp_limit):
    """``min(gate, L)`` and ``clamp(linear, -L, L)``, plus the straight-through masks."""
    if clamp_limit is None:
        return g, u, None, None
    hi, lo = _raw(fx.Float32(clamp_limit)), _raw(fx.Float32(-clamp_limit))
    g_c = fx.Float32(arith.minimumf(_raw(g), hi))
    u_c = fx.Float32(arith.minimumf(arith.maximumf(_raw(u), lo), hi))
    eq = arith.CmpFPredicate.OEQ
    return g_c, u_c, arith.cmpf(eq, _raw(g), _raw(g_c)), arith.cmpf(eq, _raw(u), _raw(u_c))


