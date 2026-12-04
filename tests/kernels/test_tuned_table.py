# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 The jax-flydsl Authors.
"""The shipped MXFP8 NT tuned table loads, and shapes outside it fall back to the default."""

import pytest

pytest.importorskip("flydsl", reason="requires the FlyDSL compiler wheel")

pytestmark = pytest.mark.integration

from jax_flydsl.kernels.grouped_gemm import grouped_gemm_mxfp8 as gg

TABLE = "grouped_gemm_mxfp8_tuned.json"


def test_table_ships_and_every_entry_is_used():
    entries = {k: v for k, v in gg._tuned_table(TABLE).items() if not k.startswith("_")}
    assert entries, "the tuned table is missing or empty"
    for key, cfg in entries.items():
        k, g, n = (int(x) for x in key.split(","))
        assert gg._load_tuned_cfg(k, g, n) == tuple(cfg)


def test_unknown_shape_has_no_entry():
    assert gg._load_tuned_cfg(12345, 7, 999) is None
    assert gg._load_tuned_wgrad_cfg(12345, 7, 999) is None
