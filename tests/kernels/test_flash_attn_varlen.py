# SPDX-License-Identifier: Apache-2.0
"""Packed-document flash attention: forward and gradients against a block-diagonal causal reference.

Documents sit back to back in one ``[total_tokens, heads, dim]`` stream; no token may attend across a
document boundary. The reference is plain fp32 attention with a causal mask restricted to equal
segment ids, differentiated with ``jax.vjp``. Lengths include one off the tile boundary and a
one-token document, and one case carries empty trailing slots (the static-shape padding the MaxText
caller needs under jit).
"""

import pytest

pytest.importorskip("flydsl", reason="requires the FlyDSL compiler wheel")

pytestmark = pytest.mark.integration

import jax
import jax.numpy as jnp
import numpy as np
from tests._numerics import frob_rel_err

from jax_flydsl.ops.flash_attn import causal_flash_attn_varlen

TOL = 2e-2


def _reference(q, k, v, seg, scale):
    qf, kf, vf = (x.astype(jnp.float32) for x in (q, k, v))
    scores = jnp.einsum("shd,thd->hst", qf, kf) * scale
    t = q.shape[0]
    mask = jnp.tril(jnp.ones((t, t), bool)) & (seg[:, None] == seg[None, :])
    probs = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf), axis=-1)
    return jnp.einsum("hst,thd->shd", probs, vf)


@pytest.mark.parametrize(
    "lens,slots,d_qk,d_v",
    [
        ([512, 300, 212], 3, 192, 128),  # DeepSeek-V3 MLA, boundary off the tile edge
        ([128, 1, 255, 640], 4, 128, 128),  # a one-token document
        ([400, 624], 5, 192, 128),  # three empty trailing slots
    ],
)
def test_forward_and_gradients_match_blockdiag_reference(lens, slots, d_qk, d_v):
    heads, total = 4, sum(lens)
    cu = np.concatenate([[0], np.cumsum(lens)]).astype(np.int32)
    cu = np.concatenate([cu, np.full(slots - len(lens), total, np.int32)])
    seg = jnp.asarray(np.repeat(np.arange(len(lens)), lens))
    kq, kk, kv, kd = jax.random.split(jax.random.PRNGKey(0), 4)
    rnd = lambda key, d: jax.random.normal(key, (total, heads, d), jnp.float32).astype(jnp.bfloat16)
    q, k, v, dout = rnd(kq, d_qk), rnd(kk, d_qk), rnd(kv, d_v), rnd(kd, d_v)
    scale = 1.0 / np.sqrt(d_qk)

    out, vjp = jax.vjp(
        lambda a, b, c: causal_flash_attn_varlen(a, b, c, jnp.asarray(cu), max(lens), scale=scale), q, k, v
    )
    ref, ref_vjp = jax.vjp(lambda a, b, c: _reference(a, b, c, seg, scale), q, k, v)

    assert out.shape == (total, heads, d_v) and out.dtype == q.dtype
    assert not np.isnan(np.asarray(out, np.float32)).any()
    assert frob_rel_err(out, ref) < TOL

    for name, got, want in zip("qkv", vjp(dout), ref_vjp(dout.astype(jnp.float32))):
        assert not np.isnan(np.asarray(got, np.float32)).any(), f"d{name} has NaN"
        assert frob_rel_err(got, want) < TOL, f"d{name}"


def test_rejects_non_int32_cu_seqlens():
    x = jnp.zeros((8, 4, 128), jnp.bfloat16)
    with pytest.raises(ValueError, match="int32"):
        causal_flash_attn_varlen(x, x, x, jnp.array([0.0, 8.0], jnp.float32), 8)
