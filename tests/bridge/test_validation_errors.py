# Copyright 2025 The jax-flydsl Authors. Licensed under the Apache License 2.0.
"""Validation errors raised by flydsl_call before bind (no GPU execution needed).

Covers buffer-count mismatch, missing scalars, and unknown scalar names -- all
raised while validating the call against the launcher layout.

Run from the repo root:
    pytest tests/bridge/test_validation_errors.py -v
    python3 -m tests.bridge.test_validation_errors
"""

import pytest

pytest.importorskip("flydsl", reason="requires the FlyDSL compiler wheel")

import jax
import jax.numpy as jnp

from jax_flydsl import flydsl_call
from tests._launchers import build_inc_inplace, build_scale

_N = 256


def _out():
    return jax.ShapeDtypeStruct((_N,), jnp.float32)


def test_buffer_count_mismatch():
    """scale has 2 buffer params; passing 2 inputs + 1 output = 3 buffers."""
    a = jnp.ones(_N, dtype=jnp.float32)
    b = jnp.ones(_N, dtype=jnp.float32)
    with pytest.raises(ValueError, match="fx.Tensor parameters"):
        flydsl_call(a, b, kernel=build_scale(_N), out_shape=_out(),
                    scalars={"alpha": 2.0})


def test_missing_scalar():
    a = jnp.ones(_N, dtype=jnp.float32)
    with pytest.raises(ValueError, match="missing scalars"):
        flydsl_call(a, kernel=build_scale(_N), out_shape=_out())


def test_unknown_scalar_name():
    a = jnp.ones(_N, dtype=jnp.float32)
    with pytest.raises(ValueError, match="unknown scalar names"):
        flydsl_call(a, kernel=build_scale(_N), out_shape=_out(),
                    scalars={"alpha": 2.0, "beta": 3.0})


def test_kernel_not_a_launcher():
    """A kernel that isn't a @flyc.jit JitFunction is rejected up front."""
    a = jnp.ones(_N, dtype=jnp.float32)
    with pytest.raises(TypeError, match="JitFunction"):
        flydsl_call(a, kernel=object(), out_shape=_out())


if __name__ == "__main__":
    test_buffer_count_mismatch()
    test_missing_scalar()
    test_unknown_scalar_name()
    test_kernel_not_a_launcher()
    print("  validation errors: PASSED")


@pytest.mark.parametrize("positions, message", [([1, 1], "distinct"), ([2], "not buffer parameters")])
def test_bad_output_positions(positions, message):
    """scale is launcher(A, C, alpha): position 2 is a scalar, and one output takes one position."""
    a = jnp.ones(_N, dtype=jnp.float32)
    with pytest.raises(ValueError, match=message):
        flydsl_call(a, kernel=build_scale(_N), out_shape=_out(), scalars={"alpha": 2.0}, output_positions=positions)


def test_alias_out_of_range():
    a = jnp.ones(_N, dtype=jnp.float32)
    with pytest.raises(ValueError, match="out of range"):
        flydsl_call(a, kernel=build_inc_inplace(_N), out_shape=_out(), input_output_aliases={1: 0})
