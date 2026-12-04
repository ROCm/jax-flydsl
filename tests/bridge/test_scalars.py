# Copyright 2025 The jax-flydsl Authors. Licensed under the Apache License 2.0.
"""Scalar handling through the bridge.

Two layers:
  * pure unit tests of the scalar coercion / bit-packing helpers (no GPU), and
  * functional tests -- float scalars verified numerically via the `scale`
    launcher, ints verified as passing through uncorrupted via `add_len`.

Every scalar reaches the kernel through one int64 slot, so a float travels as
its own bit pattern reinterpreted as an integer rather than as a converted
value. The unit tests below pin that round-trip for both widths.

Run from the repo root:
    pytest tests/bridge/test_scalars.py -v
    python3 -m tests.bridge.test_scalars
"""

import struct

import pytest

pytest.importorskip("flydsl", reason="requires the FlyDSL compiler wheel")

import jax
import jax.numpy as jnp

from jax_flydsl.flydsl_lib import _coerce_scalar, _scalar_to_int64
from tests._launchers import scale, add_len


# ---------------------------------------------------------------------------
# Unit: coercion + int64 bit-packing (no GPU)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("type_name", ["Int32", "Int64"])
def test_int_coercion_and_passthrough(type_name):
    assert _coerce_scalar(type_name, 5.0) == 5
    assert isinstance(_coerce_scalar(type_name, 5.0), int)
    # Integers pass through to the int64 slot unchanged.
    assert _scalar_to_int64(type_name, 7) == 7
    assert _scalar_to_int64(type_name, -3) == -3


def test_float32_bit_reinterpretation():
    assert isinstance(_coerce_scalar("Float32", 3), float)
    for v in (2.5, 0.25, -1.5):
        packed = _scalar_to_int64("Float32", v)
        expected = struct.unpack("<I", struct.pack("<f", v))[0]
        assert packed == expected
        # Round-trips back to the same float32 bit pattern.
        assert struct.unpack("<f", struct.pack("<I", packed))[0] == v


def test_float64_bit_reinterpretation():
    for v in (2.5, 0.25, -1.5):
        packed = _scalar_to_int64("Float64", v)
        expected = struct.unpack("<q", struct.pack("<d", v))[0]
        assert packed == expected
        assert struct.unpack("<d", struct.pack("<q", packed))[0] == v


# ---------------------------------------------------------------------------
# Functional: float scalars honored numerically. Distinct N per case so each
# gets its own cache entry -- the key is the MLIR text, which bakes the scalar
# in, so two calls differing only in the value would share one compilation.
# ---------------------------------------------------------------------------
def _check_float_scale(alpha, n, seed):
    a = jax.random.uniform(
        jax.random.PRNGKey(seed), (n,), dtype=jnp.float32, minval=-2.0, maxval=2.0
    )
    out = jax.jit(lambda x: scale(x, alpha))(a)
    out.block_until_ready()
    ref = a * jnp.float32(alpha)
    assert jnp.allclose(out, ref, rtol=1e-5, atol=1e-6), (
        f"alpha={alpha}: max_err={float(jnp.max(jnp.abs(out - ref))):.3e}"
    )


def test_float_scalar_fractional():
    _check_float_scale(2.5, n=1024, seed=0)


def test_float_scalar_lt_one():
    _check_float_scale(0.25, n=1280, seed=1)


def test_float_scalar_negative():
    _check_float_scale(-1.5, n=1536, seed=2)


# ---------------------------------------------------------------------------
# Functional: int scalar flows through uncorrupted (grid sized from `n`)
# ---------------------------------------------------------------------------
def test_int_scalar_passthrough():
    a = jnp.arange(2048, dtype=jnp.float32)
    b = jnp.ones(2048, dtype=jnp.float32) * 4.0
    out = jax.jit(add_len)(a, b)
    out.block_until_ready()
    assert jnp.allclose(out, a + b)


if __name__ == "__main__":
    for tn in ("Int32", "Int64"):
        test_int_coercion_and_passthrough(tn)
    test_float32_bit_reinterpretation()
    test_float64_bit_reinterpretation()
    print("  scalar coercion/bit-packing: PASSED")
    test_float_scalar_fractional()
    test_float_scalar_lt_one()
    test_float_scalar_negative()
    print("  float scalars: PASSED")
    test_int_scalar_passthrough()
    print("  int scalar passthrough: PASSED")
