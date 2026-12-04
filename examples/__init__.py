# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 The jax-flydsl Authors.
"""Example FlyDSL kernels wrapped for JAX via ``jax_flydsl.flydsl_call``.

Minimal, self-contained demos of authoring a FlyDSL ``@flyc.jit`` kernel and
calling it from JAX (``vec_add``, ``mul``). Useful as smoke tests for the
bridge and as a starting point for writing your own kernels.
"""
