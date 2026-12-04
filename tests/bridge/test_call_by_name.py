# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 The jax-flydsl Authors.
"""flydsl_call_by_name and compile-time (Constexpr) launcher parameters.

Launchers with many optional parameters, like the attention kernels, are driven by parameter name:
buffers the caller does not supply get a placeholder, unlisted scalars are 0, and a Constexpr
parameter is only accepted if the caller says the build compiled that feature out.
Uses the ``build_by_name`` launcher, ``launcher(A, alpha, bias, D, C)``, so what is under test is the
bridge and not any kernel's numerics.
"""

import pytest

pytest.importorskip("flydsl", reason="requires the FlyDSL compiler wheel")

import jax
import jax.numpy as jnp

from jax_flydsl import flydsl_call
from jax_flydsl.flydsl_lib import _inspect_launcher_layout, flydsl_call_by_name
from tests._launchers import build_by_name

N = 512


def _out():
    return {"C": jax.ShapeDtypeStruct((N,), jnp.float32)}


def test_constexpr_is_classified_and_takes_no_slot():
    layout = _inspect_launcher_layout(build_by_name(N))
    assert dict(zip(layout.param_names, layout.param_kinds)) == {
        "A": "buffer",
        "alpha": "scalar",
        "bias": "constexpr",
        "D": "buffer",
        "C": "buffer",
    }
    assert layout.n_buffers == 3 and layout.n_scalars == 1


def test_by_name_with_a_scalar_between_buffers_and_an_unlisted_buffer():
    """A is supplied, D (never read) is not: it gets a placeholder. alpha sits between buffers."""
    a = jnp.arange(N, dtype=jnp.float32)
    got = flydsl_call_by_name(
        build_by_name(N), inputs={"A": a}, outputs=_out(), scalars={"alpha": 3.0}, compiled_out={"bias"}
    )
    assert jnp.allclose(got["C"], a * 3.0)


def test_by_name_under_jit():
    a = jnp.arange(N, dtype=jnp.float32)
    f = jax.jit(
        lambda x: flydsl_call_by_name(
            build_by_name(N), inputs={"A": x}, outputs=_out(), scalars={"alpha": 2.0}, compiled_out={"bias"}
        )["C"]
    )
    assert jnp.allclose(f(a), a * 2.0)


def test_unexpected_compile_time_parameter_is_refused():
    """Without compiled_out naming `bias`, the build is not the kernel the caller assumed."""
    a = jnp.ones(N, dtype=jnp.float32)
    with pytest.raises(ValueError, match="'bias' is compile-time"):
        flydsl_call_by_name(build_by_name(N), inputs={"A": a}, outputs=_out(), scalars={"alpha": 1.0})


def test_flydsl_call_skips_constexpr_parameters():
    """The plain call takes buffers in launcher order, outputs by position, and no value for bias."""
    a = jnp.arange(N, dtype=jnp.float32)
    d = jnp.zeros((1,), jnp.int32)
    out = flydsl_call(
        a,
        d,
        kernel=build_by_name(N),
        out_shape=jax.ShapeDtypeStruct((N,), jnp.float32),
        scalars={"alpha": 4.0},
        output_positions=[4],
    )
    assert jnp.allclose(out, a * 4.0)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(inputs={"a": None}), r"inputs \['a'\]"),
        (dict(outputs={"c": None}), r"outputs \['c'\]"),
        (dict(scalars={"alpha": 1.0, "beta": 2.0}), r"scalars \['beta'\]"),
        (dict(scalars={"A": 1.0}), r"scalars \['A'\]"),
    ],
)
def test_misspelled_names_are_refused(kwargs, message):
    """A typo must not silently become a placeholder buffer or a zero scalar."""
    args = dict(inputs={"A": jnp.ones(N, jnp.float32)}, outputs=_out(), scalars={"alpha": 1.0}, compiled_out={"bias"})
    args.update(kwargs)
    with pytest.raises(ValueError, match=message):
        flydsl_call_by_name(build_by_name(N), **args)
