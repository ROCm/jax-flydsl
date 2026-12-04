# SPDX-License-Identifier: Apache-2.0
"""JAX integration bridge for FlyDSL GPU kernels on AMD ROCm.

This package is the generic JAX <-> FlyDSL bridge. Ready-made ops built on it
live in ``jax_flydsl.ops``; their FlyDSL kernels in ``jax_flydsl.kernels``.

Public API:
    flydsl_call            — call any @flyc.jit launcher from JAX (signature-introspecting)
    from_jax               — wrap a jax.Array for direct use with @flyc.jit (eager mode)
    JNP_DTYPE              — {"f32": jnp.float32, "f16": jnp.float16, "bf16": jnp.bfloat16}
    ELEM_BYTES             — per-element byte sizes for the same string keys
    get_rocm_arch_str      — detect the active GPU arch ("gfx942" / "gfx950" / ...)
"""

__all__ = [
    "flydsl_call",
    "from_jax",
    "JNP_DTYPE",
    "ELEM_BYTES",
    "get_rocm_arch_str",
    "__version__",
    "__version_info__",
]

# Autodetect the ROCm/LLVM env before anything touches the GPU backend. Runs
# once, non-destructively (never overrides user-set vars); replaces the need to
# source .flydsl_env. Must precede the flydsl_lib import below.
from jax_flydsl import _env as _env

_env.configure()

from jax_flydsl.flydsl_lib import flydsl_call
from jax_flydsl.adapter import from_jax
from jax_flydsl.device_utils import (
    JNP_DTYPE,
    ELEM_BYTES,
    get_rocm_arch_str,
)
from jax_flydsl.version import __version__, __version_info__
