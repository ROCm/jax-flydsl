# Copyright 2025 The jax-flydsl Authors. Licensed under the Apache License 2.0.
"""Kernel-agnostic dtype marshalling through the bridge.

Exercises a non-f32 (2-byte bf16) buffer round-tripping through the bridge.
Differing in/out dtype and wider dtype coverage (fp8/int8 -> bf16) live in the
kernel integration tests (MXFP8 grouped GEMM: fp8 in, bf16 out), since a minimal in-kernel
cast is not available on the scalar buffer_load path.

Run from the repo root:
    pytest tests/bridge/test_dtype.py -v
    python3 -m tests.bridge.test_dtype
"""

import pytest

pytest.importorskip("flydsl", reason="requires the FlyDSL compiler wheel")

import jax
import jax.numpy as jnp

from tests._launchers import bf16_copy


def test_bf16_marshalling():
    """bf16 input and output: the bridge marshals non-f32 (2-byte) buffers."""
    a = (jnp.arange(512, dtype=jnp.float32) * 0.5).astype(jnp.bfloat16)
    out = jax.jit(bf16_copy)(a)
    out.block_until_ready()
    assert out.dtype == jnp.bfloat16
    assert jnp.array_equal(out, a)


if __name__ == "__main__":
    test_bf16_marshalling()
    print("  bf16 dtype marshalling: PASSED")
