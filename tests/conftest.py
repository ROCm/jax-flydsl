# Copyright 2025 The jax-flydsl Authors. Licensed under the Apache License 2.0.
"""Shared fixtures and markers for the jax-flydsl test suite.

Imports only jax (never flydsl) so collection never errors when the FlyDSL wheel
is absent. Test modules that need FlyDSL start with
``pytest.importorskip("flydsl")`` (before importing ``tests._launchers`` or the
``examples`` kernels) so they *skip* cleanly instead of erroring.
"""

import pytest
import jax


@pytest.fixture
def unwrap():
    """Return the `_unwrap` helper (single array for one output, list for many).

    Imported lazily so this fixture never pulls in flydsl at collection time.
    """
    from tests._launchers import _unwrap

    return _unwrap


def pytest_addoption(parser):
    parser.addoption("--run-slow", action="store_true", default=False, help="run tests marked slow")


@pytest.fixture(autouse=True)
def _skip_slow_unless_asked(request):
    """Skip any test marked ``@pytest.mark.slow`` unless pytest was given ``--run-slow``."""
    if request.node.get_closest_marker("slow") and not request.config.getoption("--run-slow"):
        pytest.skip("slow: pass --run-slow to run")


@pytest.fixture(autouse=True)
def _skip_when_multi_gpu_required(request):
    """Skip any test marked ``@pytest.mark.multi_gpu`` on < 2 visible devices."""
    if request.node.get_closest_marker("multi_gpu") and jax.device_count() < 2:
        pytest.skip("requires >= 2 visible devices")
