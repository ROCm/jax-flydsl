# Copyright 2025 The jax-flydsl Authors. Licensed under the Apache License 2.0.
"""A launcher whose annotations are strings (PEP 563).

``from __future__ import annotations`` makes every annotation a string at
runtime, exercising the string / ``get_type_hints`` path of
``_inspect_launcher_layout``. Kept in its own module so the future-import does
not affect the class-object annotations used elsewhere. Import only after
``pytest.importorskip("flydsl")``.
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from jax_flydsl.kernels import buffer_ops
from flydsl.expr.typing import T

_BLOCK = 256


def build_strann_scale(N, block=_BLOCK):
    """Same shape as ``_launchers.build_scale`` but with lazy (string) annotations."""

    @flyc.kernel
    def k(A: fx.Tensor, C: fx.Tensor, alpha: fx.Float32):
        tid = fx.thread_idx.x + fx.block_idx.x * fx.Int32(block)
        ra = buffer_ops.create_buffer_resource(A, max_size=True)
        rc = buffer_ops.create_buffer_resource(C, max_size=True)
        a = buffer_ops.buffer_load(ra, tid, vec_width=1, dtype=T.f32)
        buffer_ops.buffer_store(a * alpha, rc, tid)

    @flyc.jit
    def launcher(A: fx.Tensor, C: fx.Tensor, alpha: fx.Float32):
        k(A, C, alpha).launch(grid=(N // block, 1, 1), block=(block, 1, 1))

    return launcher
