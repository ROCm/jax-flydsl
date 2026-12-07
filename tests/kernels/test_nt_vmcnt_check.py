# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The jax-flydsl Authors.
"""The bf16 GEMM compiles refuse an nt_vmcnt that would race, before building anything.

Runs without a GPU: the check fires before FlyDSL traces the kernel.
"""

import pytest

pytest.importorskip("flydsl", reason="the kernel modules import the FlyDSL compiler wheel")

from jax_flydsl.kernels.gemm_bf16 import (
    NT_VMCNT_MAX,
    _compile_dense_nn_tn,
    _compile_dense_nt,
    check_nt_vmcnt,
)
from jax_flydsl.kernels.grouped_gemm.grouped_gemm_bf16 import (
    _compile_grouped_bf16_nn,
    _compile_grouped_bf16_nt,
)

COMPILES = {
    "dense_nt": lambda v: _compile_dense_nt(256, nt_vmcnt=v),
    "dense_nn": lambda v: _compile_dense_nn_tn(256, nt_vmcnt=v),
    "dense_tn": lambda v: _compile_dense_nn_tn(256, nt_vmcnt=v, a_transpose=True),
    "grouped_nt": lambda v: _compile_grouped_bf16_nt(4, 512, 256, 2, nt_vmcnt=v),
    "grouped_nn": lambda v: _compile_grouped_bf16_nn(4, 512, 256, 2, nt_vmcnt=v),
}


@pytest.mark.parametrize("value", [-1, NT_VMCNT_MAX + 1, 64])
@pytest.mark.parametrize("compile_fn", COMPILES.values(), ids=COMPILES.keys())
def test_compile_rejects(compile_fn, value):
    with pytest.raises(ValueError, match="nt_vmcnt"):
        compile_fn(value)


@pytest.mark.parametrize("value", [-1, NT_VMCNT_MAX + 1, 64, 2.0, True, None])
def test_check_rejects(value):
    with pytest.raises(ValueError, match="nt_vmcnt"):
        check_nt_vmcnt(value)


@pytest.mark.parametrize("value", range(NT_VMCNT_MAX + 1))
def test_check_accepts(value):
    check_nt_vmcnt(value)
