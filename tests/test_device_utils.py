# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 The jax-flydsl Authors.
"""require_gfx950: ops refuse other GPUs with a clear message instead of a compile failure."""

import pytest

from jax_flydsl import device_utils


@pytest.fixture
def arch(monkeypatch):
    def set_arch(value):
        monkeypatch.setattr(device_utils, "_cached_arch", lambda: value)

    return set_arch


def test_gfx950_passes(arch):
    arch("gfx950")
    device_utils.require_gfx950("some_op")


@pytest.mark.parametrize("value", ["gfx942", "unknown"])
def test_other_arch_raises(arch, value):
    arch(value)
    with pytest.raises(RuntimeError, match=f"some_op needs a gfx950 GPU.*{value}"):
        device_utils.require_gfx950("some_op")
