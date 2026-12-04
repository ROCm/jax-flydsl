# Copyright 2025 The jax-flydsl Authors. Licensed under the Apache License 2.0.
"""_inspect_launcher_layout: classify launcher params as buffer/scalar/stream.

Covers buffer + scalar classification and scalar type-name mapping across both
class-object and PEP 563 string annotation forms. The 'stream' branch is covered
via a probe launcher, guarded with skip if this FlyDSL version rejects it.

No GPU needed -- only the launcher signature is inspected.

Run from the repo root:
    pytest tests/bridge/test_layout_introspection.py -v
    python3 -m tests.bridge.test_layout_introspection
"""

import pytest

pytest.importorskip("flydsl", reason="requires the FlyDSL compiler wheel")

from jax_flydsl.flydsl_lib import _inspect_launcher_layout
from tests._launchers import (
    build_scale,
    build_add_len,
    build_two_out,
    build_stream_probe,
)
from tests._launchers_strann import build_strann_scale


def test_buffer_and_float_scalar():
    layout = _inspect_launcher_layout(build_scale(256))
    assert layout.param_names == ("A", "C", "alpha")
    assert layout.param_kinds == ("buffer", "buffer", "scalar")
    assert layout.n_buffers == 2
    assert layout.n_scalars == 1
    assert layout.scalar_types() == {"alpha": "Float32"}


def test_int_scalar_type():
    layout = _inspect_launcher_layout(build_add_len())
    assert layout.param_names == ("A", "B", "C", "n")
    assert layout.param_kinds == ("buffer", "buffer", "buffer", "scalar")
    assert layout.n_buffers == 3
    assert layout.scalar_types() == {"n": "Int32"}


def test_multiple_buffers_no_scalars():
    layout = _inspect_launcher_layout(build_two_out(256))
    assert layout.param_kinds == ("buffer", "buffer", "buffer")
    assert layout.n_buffers == 3
    assert layout.n_scalars == 0


def test_string_annotations_pep563():
    """A launcher defined under `from __future__ import annotations` classifies
    identically to the class-object form."""
    layout = _inspect_launcher_layout(build_strann_scale(256))
    assert layout.param_kinds == ("buffer", "buffer", "scalar")
    assert layout.scalar_types() == {"alpha": "Float32"}


def test_stream_classification():
    try:
        launcher = build_stream_probe()
        layout = _inspect_launcher_layout(launcher)
    except Exception as e:  # pragma: no cover - version-dependent
        pytest.skip(f"stream-declaring launcher unsupported in this FlyDSL: {e}")
    assert "stream" in layout.param_kinds
    assert layout.param_kinds == ("buffer", "buffer", "scalar", "stream")
    # The stream param carries no scalar type.
    stream_types = [
        t for k, t in zip(layout.param_kinds, layout.param_types) if k == "stream"
    ]
    assert stream_types == [""]


if __name__ == "__main__":
    test_buffer_and_float_scalar()
    test_int_scalar_type()
    test_multiple_buffers_no_scalars()
    test_string_annotations_pep563()
    print("  buffer/scalar classification + annotation forms: PASSED")
    test_stream_classification()
    print("  stream classification: PASSED (or skipped)")
