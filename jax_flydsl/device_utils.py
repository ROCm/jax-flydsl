# SPDX-License-Identifier: Apache-2.0
"""Device + dtype helpers: string-keyed JAX dtype tables (``JNP_DTYPE``,
``ELEM_BYTES``) and AMD GPU arch detection (``get_rocm_arch_str``, ``require_gfx950``).
"""

from __future__ import annotations

import functools

import jax.numpy as jnp


JNP_DTYPE = {
    "f32": jnp.float32,
    "f16": jnp.float16,
    "bf16": jnp.bfloat16,
}

ELEM_BYTES = {
    "f32": 4,
    "f16": 2,
    "bf16": 2,
}


def get_rocm_arch_str() -> str:
    """Return the active ROCm GPU arch (e.g. ``'gfx942'``, ``'gfx950'``).

    Falls back to ``'unknown'`` when FlyDSL is not installed or no GPU is visible.
    """
    try:
        from flydsl.runtime.device import get_rocm_arch

        return str(get_rocm_arch())
    except Exception:
        return "unknown"


@functools.cache
def _cached_arch() -> str:
    return get_rocm_arch_str()


def require_gfx950(op: str) -> None:
    """Raise a clear error before *op* compiles a kernel that only exists for gfx950."""
    arch = _cached_arch()
    if not arch.startswith("gfx950"):
        raise RuntimeError(f"{op} needs a gfx950 GPU (MI355X); this GPU is {arch!r}")
