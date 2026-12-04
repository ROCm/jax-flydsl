# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 The jax-flydsl Authors.
"""Shared benchmark harness for jax-flydsl performance benchmarks.

Provides single-device pinning, L2 cache flushing, median-timing loops,
and throughput helpers. For dtype lookup tables shared with tests, see
``jax_flydsl.JNP_DTYPE`` / ``jax_flydsl.ELEM_BYTES``.
"""

from __future__ import annotations

import gc
import os
import time

import jax
import jax.numpy as jnp

# Pin to single GPU for consistent results.
_DEVICE_IDX = int(os.environ.get("FLYDSL_BENCH_DEVICE", "0"))
try:
    DEVICE = jax.devices("gpu")[_DEVICE_IDX]
except (RuntimeError, IndexError):
    DEVICE = jax.devices()[0]

jax.config.update("jax_default_device", DEVICE)

_l2_buf = None


def flush_l2():
    """Touch a 256 MB buffer to evict GPU L2 cache between timed iterations."""
    global _l2_buf
    if _l2_buf is None:
        _l2_buf = jnp.zeros(64 * 1024 * 1024, dtype=jnp.float32)
    _l2_buf = _l2_buf + 1
    _l2_buf.block_until_ready()


def bench_one(fn, *args, warmup: int = 5, iters: int = 50, flush: bool = True) -> float:
    """Time *fn(*args) and return the median latency in microseconds.

    Disables Python GC during measurement.  If *flush* is True, calls
    ``flush_l2()`` before each timed iteration.
    """
    for _ in range(warmup):
        jax.block_until_ready(fn(*args))
    gc.collect()
    gc.disable()
    try:
        times: list[float] = []
        for _ in range(iters):
            if flush:
                flush_l2()
            t0 = time.perf_counter()
            jax.block_until_ready(fn(*args))
            times.append((time.perf_counter() - t0) * 1e6)
        times.sort()
        return times[len(times) // 2]
    finally:
        gc.enable()


def compute_gbps(data_bytes: int | float, us: float) -> float:
    """GB/s from *data_bytes* transferred in *us* microseconds."""
    return data_bytes / (us * 1e-6) / 1e9


def compute_tflops(flops: int | float, us: float) -> float:
    """TFLOPS from *flops* executed in *us* microseconds."""
    return flops / (us * 1e-6) / 1e12
