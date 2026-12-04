# Copyright 2025 The jax-flydsl Authors. Licensed under the Apache License 2.0.
"""output_positions: which launcher buffer params are outputs.

Covers the shapes the kernels use: output-first, output-middle (the bf16 grouped
GEMMs use [2]), several outputs interleaved with inputs (the MXFP8 GEMM and SwiGLU
ops use e.g. [2, 5, 6]), and the default (outputs last, multi-output).

Run from the repo root:
    pytest tests/bridge/test_output_positions.py -v
    python3 -m tests.bridge.test_output_positions
"""

import pytest

pytest.importorskip("flydsl", reason="requires the FlyDSL compiler wheel")

import jax
import jax.numpy as jnp

from tests._launchers import out_first, out_interleaved, out_middle, two_out


def test_output_first():
    """Launcher (C, A) with the output buffer first: output_positions=[0]."""
    a = jnp.arange(512, dtype=jnp.float32)
    out = jax.jit(out_first)(a)
    out.block_until_ready()
    assert jnp.allclose(out, a + 1.0)


def test_output_middle():
    """Launcher (A, C, B) with the output in the middle: output_positions=[1]."""
    a = jnp.arange(512, dtype=jnp.float32)
    b = jnp.ones(512, dtype=jnp.float32) * 2.0
    out = jax.jit(out_middle)(a, b)
    out.block_until_ready()
    assert jnp.allclose(out, a + b)


def test_outputs_interleaved_with_inputs():
    """Launcher (A, C, B, D): two outputs between the inputs, output_positions=[1, 3]."""
    a = jnp.arange(512, dtype=jnp.float32)
    b = jnp.ones(512, dtype=jnp.float32) * 2.0
    c, d = jax.jit(out_interleaved)(a, b)
    assert jnp.allclose(c, a + b)
    assert jnp.allclose(d, a * b)


def test_default_outputs_last():
    """Default output_positions = last N buffers (two-output kernel)."""
    a = jnp.arange(512, dtype=jnp.float32)
    c, d = jax.jit(two_out)(a)
    c.block_until_ready()
    d.block_until_ready()
    assert jnp.allclose(c, a + 1.0)
    assert jnp.allclose(d, a * 2.0)


if __name__ == "__main__":
    test_output_first()
    print("  output-first: PASSED")
    test_output_middle()
    print("  output-middle: PASSED")
    test_outputs_interleaved_with_inputs()
    print("  outputs interleaved: PASSED")
    test_default_outputs_last()
    print("  default outputs-last: PASSED")
