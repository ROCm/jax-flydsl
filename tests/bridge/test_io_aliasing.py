# Copyright 2025 The jax-flydsl Authors. Licensed under the Apache License 2.0.
"""input_output_aliases: in-place mutation + jax argument donation.

The aliased input is counted once by flydsl_call (n_inputs + n_outputs -
n_aliased == n_buffers), so the launcher is a single in-place buffer (reads C,
writes C+1 to C).

Run from the repo root:
    pytest tests/bridge/test_io_aliasing.py -v
    python3 -m tests.bridge.test_io_aliasing
"""

import pytest

pytest.importorskip("flydsl", reason="requires the FlyDSL compiler wheel")

import jax
import jax.numpy as jnp

from tests._launchers import add_inplace, inc_inplace


def test_aliased_inplace_correct():
    """out == in + 1 with the single output aliased onto the single input."""
    a = jnp.arange(512, dtype=jnp.float32)
    out = jax.jit(inc_inplace)(a)
    out.block_until_ready()
    assert jnp.allclose(out, jnp.arange(512, dtype=jnp.float32) + 1.0)


def test_donation_consumes_input():
    """Under donate_argnums=0 the input buffer is donated (consumed) and the
    result is still correct."""
    a = jnp.arange(512, dtype=jnp.float32)
    expected = jnp.arange(512, dtype=jnp.float32) + 1.0
    f = jax.jit(inc_inplace, donate_argnums=0)
    out = f(a)
    out.block_until_ready()
    assert jnp.allclose(out, expected)
    # Donation engaged: the donated input array is consumed/deleted.
    assert a.is_deleted()


def test_aliased_first_input_does_not_shift_later_inputs():
    """Input 0 is aliased onto the output, so the launcher's only input slot must get b, not a."""
    a = jnp.arange(512, dtype=jnp.float32)
    b = jnp.full((512,), 10.0, jnp.float32)
    out = jax.jit(add_inplace)(a, b)
    assert jnp.allclose(out, a + b)


if __name__ == "__main__":
    test_aliased_inplace_correct()
    print("  aliased in-place: PASSED")
    test_donation_consumes_input()
    print("  donation consumes input: PASSED")
