# SPDX-License-Identifier: Apache-2.0
"""Causal flash attention with a separate V width: forward and both gradients.

Checked against plain fp32 attention with a causal mask and ``jax.vjp``. The
shapes are DeepSeek-V3's MLA heads (Q/K 192, V 128) and a symmetric head, and one
sequence length that is not a multiple of the kernel's tile, so a masking or
bounds mistake in the last block shows up.
"""

import pytest

pytest.importorskip("flydsl", reason="requires the FlyDSL compiler wheel")

# Integration test: builds a FlyDSL kernel (imports flydsl at build time).
pytestmark = pytest.mark.integration

import jax
import jax.numpy as jnp
import numpy as np
from tests._numerics import frob_rel_err

from jax_flydsl.ops.flash_attn import flash_attn

# bf16 inputs and outputs: one rounding on the way out plus the online-softmax
# reordering. A wrong mask, stride or scale is off by order one.
TOL = 2e-2


def _reference(q, k, v, scale):
    qf, kf, vf = (x.astype(jnp.float32) for x in (q, k, v))
    scores = jnp.einsum("bshd,bthd->bhst", qf, kf) * scale
    seq = q.shape[1]
    mask = jnp.tril(jnp.ones((seq, seq), bool))
    probs = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf), axis=-1)
    return jnp.einsum("bhst,bthd->bshd", probs, vf)


def _inputs(batch, seq, heads, d_qk, d_v, seed=0):
    kq, kk, kv, kd = jax.random.split(jax.random.PRNGKey(seed), 4)
    q = jax.random.normal(kq, (batch, seq, heads, d_qk), jnp.float32).astype(jnp.bfloat16)
    k = jax.random.normal(kk, (batch, seq, heads, d_qk), jnp.float32).astype(jnp.bfloat16)
    v = jax.random.normal(kv, (batch, seq, heads, d_v), jnp.float32).astype(jnp.bfloat16)
    dout = jax.random.normal(kd, (batch, seq, heads, d_v), jnp.float32).astype(jnp.bfloat16)
    return q, k, v, dout


@pytest.mark.parametrize(
    "batch,seq,heads,d_qk,d_v",
    [
        (1, 512, 4, 192, 128),  # DeepSeek-V3 MLA
        (2, 300, 4, 192, 128),  # sequence off the tile boundary
        (1, 512, 4, 128, 128),  # symmetric head
    ],
)
def test_forward_and_gradients_match_reference(batch, seq, heads, d_qk, d_v):
    q, k, v, dout = _inputs(batch, seq, heads, d_qk, d_v)
    scale = 1.0 / np.sqrt(d_qk)

    out, vjp = jax.vjp(lambda a, b, c: flash_attn(a, b, c, scale=scale), q, k, v)
    ref, ref_vjp = jax.vjp(lambda a, b, c: _reference(a, b, c, scale), q, k, v)

    assert out.shape == (batch, seq, heads, d_v) and out.dtype == q.dtype
    assert not np.isnan(np.asarray(out, np.float32)).any()
    assert frob_rel_err(out, ref) < TOL

    grads = vjp(dout)
    ref_grads = ref_vjp(dout.astype(jnp.float32))
    for name, got, want in zip("qkv", grads, ref_grads):
        assert got.shape == want.shape, name
        assert not np.isnan(np.asarray(got, np.float32)).any(), f"d{name} has NaN"
        assert frob_rel_err(got, want) < TOL, f"d{name}"


def test_works_under_jit():
    q, k, v, dout = _inputs(1, 512, 4, 192, 128)
    scale = 1.0 / np.sqrt(192)
    step = jax.jit(jax.grad(lambda a, b, c: jnp.sum(flash_attn(a, b, c, scale=scale) * dout), argnums=(0, 1, 2)))
    grads = step(q, k, v)
    want = jax.grad(
        lambda a, b, c: jnp.sum(_reference(a, b, c, scale) * dout.astype(jnp.float32)), argnums=(0, 1, 2)
    )(q, k, v)
    for got, ref in zip(grads, want):
        assert frob_rel_err(got, ref) < TOL


def test_rejects_unsupported_inputs():
    q, k, v, _ = _inputs(1, 128, 4, 192, 128)
    with pytest.raises(ValueError, match="inconsistent shapes"):
        flash_attn(q, k[:, :64], v)
    with pytest.raises(ValueError, match="dtype"):
        flash_attn(q.astype(jnp.float32), k.astype(jnp.float32), v.astype(jnp.float32))


def test_named_residuals_skip_the_forward_recompute():
    """Under remat, saving the residual name keeps the forward kernel out of the backward."""
    q, k, v, dout = _inputs(1, 256, 4, 192, 128)
    scale = 1.0 / np.sqrt(192)
    policy = jax.checkpoint_policies.save_only_these_names("context")

    def launches(name):
        f = lambda a, b, c: jnp.sum(flash_attn(a, b, c, scale=scale, residual_name=name) * dout)
        grad = jax.grad(jax.checkpoint(f, policy=policy), argnums=(0, 1, 2))
        return str(jax.make_jaxpr(grad)(q, k, v)).count("flydsl_call")

    # Without the name: forward, forward again under remat, dQ, dK/dV. With it: no second forward.
    assert launches("context") == launches(None) - 1

