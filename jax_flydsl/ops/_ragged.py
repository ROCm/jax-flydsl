# SPDX-License-Identifier: Apache-2.0
"""Passing ragged-group index tables between JAX and kernels that read them as int64.

The MoE kernels take their group offsets and sizes as int64 device buffers. JAX
runs with x64 disabled, where ``jnp.int64`` silently degrades to int32 -- a
kernel handed that array would stride 8 bytes through 4-byte data and read
garbage, with nothing raising. Since a kernel only takes the base pointer, an
int32 array of ``[value, 0]`` pairs is byte-identical to little-endian int64 and
sidesteps x64 entirely. Safe because ``checked_offsets`` keeps offsets
non-negative, and they stay far below 2**31.

Kernels that *write* these tables need the same trick read backwards, which is
what ``from_i64_bytes`` is for.
"""

import jax
import jax.numpy as jnp


def as_i64_bytes(x: jax.Array) -> jax.Array:
    """Widen an int32 index table to the int64 byte layout a kernel reads."""
    x = x.astype(jnp.int32)
    return jnp.stack([x, jnp.zeros_like(x)], axis=1).reshape(-1)


def from_i64_bytes(x: jax.Array) -> jax.Array:
    """Narrow a kernel-written int64 table back to int32, dropping the high words."""
    return x.reshape(-1, 2)[:, 0]


def i64_bytes_len(n: int) -> int:
    """Length of the int32 buffer holding ``n`` int64 entries."""
    return 2 * n


def checked_offsets(name: str, offsets: jax.Array, g: int | None, rows: int) -> jax.Array:
    """Check a ``[G + 1]`` offset table's shape and dtype, and clamp its values into ``[0, rows]``.

    The values are traced, so they cannot be checked on the host. Clamping and a running
    max make any input safe for the kernels: a bad table gives wrong groups, never an
    out-of-bounds access. Correct tables pass through unchanged.
    """
    if offsets.ndim != 1 or offsets.shape[0] < 2 or (g is not None and offsets.shape[0] != g + 1):
        want = "[G+1]" if g is None else f"[G+1]={g + 1}"
        raise ValueError(f"{name}: group_offsets must be {want}, got shape {offsets.shape}")
    if not jnp.issubdtype(offsets.dtype, jnp.integer):
        raise ValueError(f"{name}: group_offsets must be integers, got {offsets.dtype}")
    return jax.lax.cummax(jnp.clip(offsets.astype(jnp.int32), 0, rows))


def zero_outside(x: jax.Array, offsets: jax.Array) -> jax.Array:
    """Zero the rows of ``x`` outside ``[offsets[0], offsets[-1])``, which the grouped kernels never write."""
    rows = jnp.arange(x.shape[0], dtype=jnp.int32)
    live = (rows >= offsets[0]) & (rows < offsets[-1])
    return jnp.where(live[:, None], x, jnp.zeros((), x.dtype))

