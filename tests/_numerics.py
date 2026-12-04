# Copyright 2025 The jax-flydsl Authors. Licensed under the Apache License 2.0.
"""Error metrics and index helpers shared by the kernel tests.

Two metrics, deliberately kept distinct rather than collapsed into one: they
answer different questions and the tolerances written against them are not
interchangeable. Use :func:`max_rel_err` when a single bad element has to fail
the test, which is what catches a misplaced tile or a mis-indexed scale, and
:func:`frob_rel_err` when the comparison is against quantized math whose
per-element error is expected and only the aggregate is meaningful.

Leading underscore so pytest does not collect it, matching ``tests/_launchers``.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np


def max_rel_err(got, want) -> float:
    """Largest elementwise deviation, relative to the largest expected value."""
    got = np.asarray(got, np.float32)
    want = np.asarray(want, np.float32)
    return np.abs(got - want).max() / (np.abs(want).max() + 1e-9)


def frob_rel_err(got, want) -> float:
    """Frobenius norm of the error, relative to the norm of the expected value."""
    got = np.asarray(got, np.float32)
    want = np.asarray(want, np.float32)
    return np.linalg.norm(got - want) / (np.linalg.norm(want) + 1e-30)


def offsets_from_sizes(sizes) -> jnp.ndarray:
    """Per-group row counts -> the [G+1] cumulative offsets a grouped GEMM reads."""
    return jnp.asarray(np.concatenate([[0], np.cumsum(sizes)]).astype(np.int32))
