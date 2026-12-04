# Copyright 2025 The jax-flydsl Authors. Licensed under the Apache License 2.0.
"""from_jax adapter: wraps a jax.Array into FlyDSL's JitArgument protocol (DLPack).

Run from the repo root:
    pytest tests/bridge/test_adapter.py -v
    python3 -m tests.bridge.test_adapter
"""

import pytest

pytest.importorskip("flydsl", reason="requires the FlyDSL compiler wheel")

import jax.numpy as jnp

from jax_flydsl import from_jax


def test_from_jax_adapter_protocol():
    """from_jax preserves shape/dtype and builds MLIR types plus the C ABI spec
    inside an ir.Context, exactly as build_module() drives them during lowering."""
    from flydsl._mlir import ir

    a = jnp.arange(256, dtype=jnp.float32)
    adaptor = from_jax(a)

    assert adaptor._orig_dtype == a.dtype
    assert tuple(adaptor._orig_shape) == a.shape
    assert adaptor.dladaptor is not None  # DLPack export succeeded

    # Static memref: the bridge passes one pointer per tensor, so the ABI spec
    # must stay a single slot with no packed shape/stride operands.
    assert not adaptor.is_layout_dynamic

    # The protocol dunders build MLIR types -> require an active ir.Context.
    with ir.Context():
        ir_types = adaptor.__get_ir_types__()
    abi_spec = adaptor.__c_abi_spec__()
    assert ir_types is not None and len(ir_types) >= 1
    assert len(abi_spec) == 1


if __name__ == "__main__":
    test_from_jax_adapter_protocol()
    print("  from_jax adapter: PASSED")
