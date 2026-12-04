# Copyright 2025 The jax-flydsl Authors. Licensed under the Apache License 2.0.
"""Direct per-device dispatch (no JAX sharding / mesh / collectives).

The bridge builds one ExecutionEngine per device and the C trampoline routes to
the buffer's device. This pins that path directly by placing a tiny launcher's
inputs on each device in turn and checking the result lands there.

Run from the repo root:
    pytest tests/bridge/test_device_dispatch.py -v
    python3 -m tests.bridge.test_device_dispatch
"""

import pytest

pytest.importorskip("flydsl", reason="requires the FlyDSL compiler wheel")

import jax
import jax.numpy as jnp

from examples.vec_add import vec_add
from tests._launchers import _unwrap


@pytest.mark.multi_gpu
def test_runs_on_each_device():
    n = 1024
    for d in jax.devices():
        a = jax.device_put(jnp.arange(n, dtype=jnp.float32), d)
        b = jax.device_put(jnp.ones(n, dtype=jnp.float32), d)
        out = _unwrap(jax.jit(vec_add)(a, b))
        out.block_until_ready()
        assert jnp.allclose(out, jnp.arange(n, dtype=jnp.float32) + 1.0), f"device {d}"
        assert d in out.devices(), f"output not on device {d}: {out.devices()}"


if __name__ == "__main__":
    if jax.device_count() < 2:
        print("Skipping: needs >= 2 devices")
        raise SystemExit(0)
    test_runs_on_each_device()
    print("  per-device dispatch: PASSED")
