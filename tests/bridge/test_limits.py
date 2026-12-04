# Copyright 2025 The jax-flydsl Authors. Licensed under the Apache License 2.0.
"""The Python and C halves of the bridge agree on their shared constants.

bridge.py reads MAX_ARGS, MAX_DEVICES and the HIP soname list out of the
compiled library rather than keeping copies. These tests pin the values to the
``.c`` itself, so a copy reappearing on either side fails here.

Run from the repo root:
    pytest tests/bridge/test_limits.py -v
"""

import re
from pathlib import Path

import pytest

pytest.importorskip("flydsl", reason="requires the FlyDSL compiler wheel")

from jax_flydsl import bridge

_SOURCE = (Path(bridge.__file__).parent / "_flydsl_bridge.c").read_text()


def _define(name: str) -> int:
    m = re.search(rf"^#define\s+{name}\s+(\d+)", _SOURCE, re.MULTILINE)
    assert m, f"{name} not #defined in _flydsl_bridge.c"
    return int(m.group(1))


@pytest.mark.parametrize(
    "accessor,define",
    [
        (bridge.max_args, "MAX_ARGS"),
        (bridge.max_devices, "MAX_DEVICES"),
        (bridge.max_compiles, "MAX_COMPILES"),
    ],
)
def test_limits_come_from_the_c_source(accessor, define):
    assert accessor() == _define(define)


def test_opaque_magic_comes_from_the_c_source():
    m = re.search(r"^#define\s+FLYDSL_OPAQUE_MAGIC\s+(0x[0-9A-Fa-f]+)", _SOURCE, re.MULTILINE)
    assert m, "FLYDSL_OPAQUE_MAGIC not #defined in _flydsl_bridge.c"
    assert bridge.opaque_magic() == int(m.group(1), 16)


def test_hip_sonames_come_from_the_c_source():
    listed = re.findall(r'"(libamdhip64\.so[^"]*)"', _SOURCE)
    assert listed, "no HIP sonames found in _flydsl_bridge.c"
    assert bridge._hip_sonames() == tuple(listed)


def test_make_opaque_reports_the_c_arg_limit():
    n = bridge.max_args() + 1
    with pytest.raises(ValueError, match=f"MAX_ARGS={bridge.max_args()}"):
        bridge.make_opaque(0, [0] * n, [0] * n)


def test_register_compile_reports_the_c_device_limit():
    too_many = [0] * (bridge.max_devices() + 1)
    with pytest.raises(ValueError, match=f"1, {bridge.max_devices()}"):
        bridge.register_compile(too_many)


def test_opaque_encodes_the_call_site():
    """Two call sites differing only in a scalar must produce different bytes."""
    a = bridge.make_opaque(0, [0, 0, 1], [0, 0, 2], buf_idx=[0, 1, 0])
    b = bridge.make_opaque(0, [0, 0, 1], [0, 0, 7], buf_idx=[0, 1, 0])
    assert a != b
    assert len(a) == len(b) == 16 + 16 * 3
