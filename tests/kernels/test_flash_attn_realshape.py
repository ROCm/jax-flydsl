# SPDX-License-Identifier: Apache-2.0
"""Flash attention accuracy at the shapes DeepSeek-V3's MLA actually runs.

The other attention tests use small shapes. These use the real ones, 128 heads with Q/K 192
and V 128 wide, a 4096-token row, dense and packed (varlen), and compare against float32
attention one chunk of heads at a time. Each test prints one ``ACC|`` line with the measured
relative errors, so a run shows how large the error really is, not only that it passed; the
bounds are generous and meant to catch a wrong mask, stride or scale (all off by order one).

Slow (a minute or more): the float32 reference dominates.
"""

import pytest

pytest.importorskip("flydsl", reason="requires the FlyDSL compiler wheel")

# Integration test: builds a FlyDSL kernel (imports flydsl at build time).
pytestmark = pytest.mark.integration

import jax
import jax.numpy as jnp
import numpy as np
from tests._numerics import frob_rel_err

from jax_flydsl.ops.flash_attn import causal_flash_attn_varlen, flash_attn

BF16_FLOOR = 2.0**-9  # relative rounding error of one bf16 store, about 0.2%


def acc(name, **errs):
    print("ACC|" + name + "|" + " ".join(f"{k}={v:.4f}" for k, v in errs.items()), flush=True)


def f32(x):
    return x.astype(jnp.float32)


def bf16_floor(ref):
    return frob_rel_err(ref.astype(jnp.bfloat16), ref)


def _normal(rng, shape, scale=1.0):
    return jnp.asarray(rng.standard_normal(shape) * scale, jnp.bfloat16)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


HEADS, DQK, DV, SEQ = 128, 192, 128, 4096
HEAD_CHUNK = 8  # reference attention one chunk of heads at a time to bound memory


def _ref_attn(q, k, v, scale):
    """Causal fp32 attention for one document. q, k: [T, h, Dqk]; v: [T, h, Dv]."""
    s = jnp.einsum("shd,thd->hst", q, k) * scale
    t = q.shape[0]
    mask = jnp.tril(jnp.ones((t, t), bool))
    p = jax.nn.softmax(jnp.where(mask, s, -jnp.inf), axis=-1)
    return jnp.einsum("hst,thd->shd", p, v)


def _ref_attn_vjp(q, k, v, dout, scale):
    """Outputs and gradients of one document, computed head-chunk by head-chunk in fp32."""
    outs, dqs, dks, dvs = [], [], [], []
    for h0 in range(0, q.shape[1], HEAD_CHUNK):
        sl = slice(h0, h0 + HEAD_CHUNK)
        o, vjp = jax.vjp(lambda a, b, c: _ref_attn(a, b, c, scale), f32(q[:, sl]), f32(k[:, sl]), f32(v[:, sl]))
        dq, dk, dv = vjp(f32(dout[:, sl]))
        outs.append(o), dqs.append(dq), dks.append(dk), dvs.append(dv)
    cat = lambda xs: jnp.concatenate(xs, axis=1)
    return cat(outs), cat(dqs), cat(dks), cat(dvs)


def _qkv(rng, tokens):
    mk = lambda d: _normal(rng, (tokens, HEADS, d))
    return mk(DQK), mk(DQK), mk(DV), mk(DV)


def test_flash_attention_dense_full_row(rng):
    q, k, v, dout = _qkv(rng, SEQ)
    scale = 1.0 / np.sqrt(DQK)
    out, vjp = jax.vjp(lambda a, b, c: flash_attn(a[None], b[None], c[None], scale=scale)[0], q, k, v)
    dq, dk, dv = vjp(dout)
    ref_o, ref_dq, ref_dk, ref_dv = _ref_attn_vjp(q, k, v, dout, scale)
    e = dict(out=frob_rel_err(out, ref_o), dq=frob_rel_err(dq, ref_dq), dk=frob_rel_err(dk, ref_dk), dv=frob_rel_err(dv, ref_dv))
    acc("flash dense S=4096 H=128", bf16_floor=bf16_floor(ref_o), **e)
    assert e["out"] < 0.02 and max(e["dq"], e["dk"], e["dv"]) < 0.03, f"attention errors {e}"


@pytest.mark.parametrize(
    "lens",
    [
        [4096] * 6,  # six full rows (the synthetic-data case through the varlen path)
        [1500, 2596, 3000, 1096, 200, 3896, 4096, 1, 2000, 2095, 1],  # ragged, a one-token doc, off-tile lengths
        [63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049, 4096, 1],  # tile edges
    ],
    ids=["full_rows", "ragged", "tile_edges"],
)
def test_flash_attention_varlen_real_size(rng, lens):
    total = sum(lens)
    slots = 6 * 9
    cu = np.concatenate([[0], np.cumsum(lens)]).astype(np.int32)
    cu = np.concatenate([cu, np.full(slots + 1 - len(cu), total, np.int32)])
    q, k, v, dout = _qkv(rng, total)
    scale = 1.0 / np.sqrt(DQK)
    out, vjp = jax.vjp(lambda a, b, c: causal_flash_attn_varlen(a, b, c, jnp.asarray(cu), max(lens), scale=scale), q, k, v)
    dq, dk, dv = vjp(dout)

    ref = [_ref_attn_vjp(q[s:e], k[s:e], v[s:e], dout[s:e], scale) for s, e in zip(cu[:-1], cu[1:]) if e > s]
    cat = lambda i: jnp.concatenate([r[i] for r in ref])
    errs = dict(out=frob_rel_err(out, cat(0)), dq=frob_rel_err(dq, cat(1)), dk=frob_rel_err(dk, cat(2)), dv=frob_rel_err(dv, cat(3)))
    # A boundary leak shows up in the short documents first, so also check the worst document.
    worst = max(frob_rel_err(out[s:e], r[0]) for (s, e), r in zip(zip(cu[:-1], cu[1:]), ref))
    acc(f"flash varlen docs={len(lens)} tokens={total}", worst_doc_out=worst, **errs)
    assert errs["out"] < 0.02 and max(errs["dq"], errs["dk"], errs["dv"]) < 0.03, f"varlen errors {errs}"
    assert worst < 0.03, f"a document differs: {worst:.3f}"
