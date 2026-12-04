# SPDX-License-Identifier: Apache-2.0
"""JAX array adapter for FlyDSL's JitArgument protocol.

FlyDSL's MLIR emission needs to know the shape, dtype, and memory layout
of every kernel argument.  It does this through a ``JitArgumentRegistry``
that maps Python types to adaptor classes.  Out of the box, FlyDSL only
registers ``torch.Tensor``.

This module registers ``jax.Array`` instead, so ``convert_to_jit_arguments``
(called by ``build_module``) can infer MLIR types directly from JAX arrays
— eliminating the torch dependency entirely.

The adaptor uses DLPack (``jax.Array.__dlpack__``) to hand FlyDSL's C++
``DLTensorAdaptor`` the raw GPU pointer and tensor metadata.

Two entry points:
    ensure_registered()  — called once at import time by flydsl_lib.py
    from_jax(array)      — public API for eager-mode @flyc.jit calls

Ported from ROCm/FlyDSL PR #257 (wenchenvincent).
"""

from __future__ import annotations

import threading
from typing import Optional

import jax
import jax.numpy as jnp

from flydsl.compiler.jit_argument import DLTensorJitArg
from flydsl.expr.typing import Tensor

_JAX_FLOAT8_DTYPES = tuple(
    dt
    for dt in (
        getattr(jnp, "float8_e3m4", None),
        getattr(jnp, "float8_e4m3", None),
        getattr(jnp, "float8_e4m3fn", None),
        getattr(jnp, "float8_e4m3fnuz", None),
        getattr(jnp, "float8_e4m3b11fnuz", None),
        getattr(jnp, "float8_e5m2", None),
        getattr(jnp, "float8_e5m2fnuz", None),
        getattr(jnp, "float8_e8m0fnu", None),
    )
    if dt is not None
)

_registered = False
_register_lock = threading.Lock()


def ensure_registered():
    """Register JaxTensorAdaptor with FlyDSL's JitArgumentRegistry (once)."""
    global _registered
    if _registered:
        return
    with _register_lock:
        if _registered:
            return
        from flydsl.compiler.jit_argument import JitArgumentRegistry

        JitArgumentRegistry.register(jax.Array, dsl_type=Tensor)(JaxTensorAdaptor)
        _registered = True


class _Stream0Dlpack:
    """Pin DLPack export to stream 0.

    ``DLTensorJitArg`` probes ``__dlpack__(stream=-1)`` first, which is a torch
    convention; JAX segfaults on it. Every export here goes through stream 0,
    whatever stream the caller asks for.
    """

    __slots__ = ("array",)

    def __init__(self, array: jax.Array):
        self.array = array

    def __dlpack__(self, stream=None):
        return self.array.__dlpack__(stream=0)

    def __dlpack_device__(self):
        return self.array.__dlpack_device__()


class JaxTensorAdaptor(DLTensorJitArg):
    """Adapt a ``jax.Array`` to FlyDSL's JitArgument protocol via DLPack.

    ``dynamic_layout`` is forced off: a layout-dynamic memref makes FlyDSL pack
    shape/stride operands alongside each pointer, but the custom call in
    ``_flydsl_bridge.c`` passes one pointer per tensor. The static memref is what
    that ABI implements.
    """

    def __init__(
        self,
        array: jax.Array,
        assumed_align: Optional[int] = None,
        use_32bit_stride: bool = False,
    ):
        array = jax.device_put(array)
        self._orig_dtype = array.dtype
        self._orig_shape = array.shape

        # JAX's fp8 dtypes have no DLPack encoding; the kernels treat those
        # buffers as raw bytes anyway, so hand DLPack a uint8 view.
        dlpack_array = array
        if _JAX_FLOAT8_DTYPES and array.dtype in _JAX_FLOAT8_DTYPES:
            dlpack_array = array.view(jnp.uint8)
        self._array_keepalive = dlpack_array

        super().__init__(
            _Stream0Dlpack(dlpack_array),
            assumed_align=assumed_align,
            use_32bit_stride=use_32bit_stride,
            dynamic_layout=False,
        )


def from_jax(
    array: jax.Array,
    *,
    assumed_align: Optional[int] = None,
    use_32bit_stride: bool = False,
) -> JaxTensorAdaptor:
    """Wrap a JAX array for use with ``@flyc.jit`` functions."""
    ensure_registered()
    return JaxTensorAdaptor(array, assumed_align, use_32bit_stride)
