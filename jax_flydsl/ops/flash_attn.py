# SPDX-License-Identifier: Apache-2.0
"""Causal flash attention over FlyDSL's gfx950 attention kernels, as differentiable JAX ops.

The kernels are bundled in ``jax_flydsl/kernels/attention`` (vendored from ROCm/FlyDSL; see jax_flydsl/THIRD_PARTY_NOTICES.md), so nothing
beyond the FlyDSL compiler wheel is needed.

Two entry points:

* ``flash_attn``: full rows, ``[batch, seq, heads, dim]``.
* ``causal_flash_attn_varlen``: several documents packed into one ``[total_tokens, heads, dim]`` stream, with
  ``cu_seqlens`` marking where each starts; no token attends across a boundary.

Both allow a V width different from the Q/K width. They were written and tested for DeepSeek-V3's MLA, which scores
192-wide queries and keys (128 nope + 64 rope) and reads 128-wide values, with one key and value per head. Nothing here
is specific to that model beyond the shapes the tests cover; other widths (for example DeepSeek-V4's 512-wide head) are
untested.

Contract of ``flash_attn`` (``causal_flash_attn_varlen`` documents its own in its docstring):

* ``q``: ``[batch, seq, heads, d_qk]`` bf16 or fp16.
* ``k``: ``[batch, seq, kv_heads, d_qk]``; ``heads`` a multiple of ``kv_heads``.
* ``v``: ``[batch, seq, kv_heads, d_v]``.
* returns ``[batch, seq, heads, d_v]`` in the dtype of ``q``.

Causal, full rows, self-attention only. The tensors keep MaxText's BSHD layout:
the kernel takes strides, so nothing is transposed. ``scale`` defaults to
``1/sqrt(d_qk)``; pass ``1.0`` when the query is already scaled.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax.ad_checkpoint import checkpoint_name

from jax_flydsl.device_utils import get_rocm_arch_str
from jax_flydsl.flydsl_lib import flydsl_call_by_name

# ``common.WINDOW_TOPLEFT`` as the left bound and 0 as the right: top-left causal,
# with the left sentinel resolved against each sequence's own length.
_WINDOW_TOPLEFT = -2147483647

# Optional features the builders compile out. Their launcher parameters become
# compile-time constants with nothing to pass; any other one means the build is
# not the plain dense causal kernel this op assumes.
_COMPILED_OUT = frozenset(
    {"workspace", "block_table", "block_table_stride", "alibi_slopes", "alibi_stride_b", "sink"}
)

_DTYPE_STR = {jnp.dtype(jnp.bfloat16): "bf16", jnp.dtype(jnp.float16): "f16"}


@functools.lru_cache(maxsize=None)
def _launchers(hdim_qk: int, hdim_v: int, dtype_str: str):
    """The forward, dQ and dK/dV launchers for one head-dim pair."""
    from jax_flydsl.kernels.attention import dispatch
    from jax_flydsl.kernels.attention.flash_attn_gfx950_config import FmhaInputMetadata

    arch = get_rocm_arch_str()
    backend = dispatch.backend_for(arch)
    if backend is None:
        raise RuntimeError(f"flash_attn: no FlyDSL attention backend for {arch!r}; it needs gfx950")
    meta = FmhaInputMetadata(dtype_str=dtype_str, head_dim=hdim_qk, head_dim_v=hdim_v, window=True)

    def build(kind):
        knobs = getattr(backend, f"{kind}_knobs")(arch).resolve(meta)
        return getattr(backend, f"build_{kind}")(meta, knobs).launcher

    return build("fwd"), build("dq"), build("dkdv")


def _launch(launcher, *, inputs, outputs, scalars):
    return flydsl_call_by_name(launcher, inputs=inputs, outputs=outputs, scalars=scalars, compiled_out=_COMPILED_OUT)


def _bshd_strides(x: jax.Array) -> tuple[int, int, int]:
    """(batch, head, seq) strides of a contiguous [B, S, H, D] array."""
    _, s, h, d = x.shape
    return s * h * d, d, h * d


def _common_scalars(q, k, v, scale):
    b, s, hq, dq = q.shape
    hk, dv = k.shape[2], v.shape[3]
    out = {
        "batch_size": b,
        "Max_seqlen_q": s,
        "Max_seqlen_k": s,
        "Window_left": _WINDOW_TOPLEFT,
        "Window_right": 0,
        "dropout_scale": 1.0,
        "num_head_q": hq,
        "num_head_k": hk,
        "hdim_qk": dq,
        "hdim_vo": dv,
        "sm_scale": scale,
    }
    for name, x in (("q", q), ("k", k), ("v", v)):
        out[f"stride_{name}_batch"], out[f"stride_{name}_head"], out[f"stride_{name}_seq"] = _bshd_strides(x)
    return out


def _check(q, k, v):
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"flash_attn: q, k, v must be [batch, seq, heads, dim], got {q.shape} {k.shape} {v.shape}")
    b, s, hq, dq = q.shape
    if k.shape[:2] != (b, s) or v.shape[:2] != (b, s) or k.shape[2] != v.shape[2] or k.shape[3] != dq:
        raise ValueError(f"flash_attn: inconsistent shapes q={q.shape} k={k.shape} v={v.shape}")
    if hq % k.shape[2]:
        raise ValueError(f"flash_attn: {hq} query heads is not a multiple of {k.shape[2]} kv heads")
    if q.dtype != k.dtype or q.dtype != v.dtype or jnp.dtype(q.dtype) not in _DTYPE_STR:
        raise ValueError(f"flash_attn: q, k, v must share one dtype, bf16 or fp16; got {q.dtype} {k.dtype} {v.dtype}")
    if dq % 8 or v.shape[3] % 8:
        raise ValueError(f"flash_attn: head dims must be multiples of 8, got {dq} and {v.shape[3]}")


def _varlen_args(cu_seqlens, max_seqlen):
    """Launcher inputs and scalars for tight packed documents (the kernel's ``varlen_compact`` mode).

    The kernel decodes ``varlen_bits`` at runtime, so this reuses the dense build: q/k/v are one
    ``[1, total_tokens, H, D]`` batch slot and ``cu_seqlens`` says where each document starts.
    """
    from jax_flydsl.kernels.attention import abi

    bits = abi.varlen_bits(abi.VARLEN_COMPACT_SIDE, abi.VARLEN_COMPACT_SIDE, abi.VARLEN_LSE_LAYOUT_HT)
    scalars = {"varlen_bits": bits, "num_seqlens": cu_seqlens.shape[0] - 1}
    scalars["Max_seqlen_q"] = scalars["Max_seqlen_k"] = max_seqlen
    return {"seqinfo_q0": cu_seqlens, "seqinfo_k0": cu_seqlens}, scalars


def _forward(q, k, v, scale, varlen=None):
    _check(q, k, v)
    b, s, hq, _ = q.shape
    dv = v.shape[3]
    fwd, _, _ = _launchers(q.shape[3], dv, _DTYPE_STR[jnp.dtype(q.dtype)])
    scalars = _common_scalars(q, k, v, scale)
    extra_inputs = {}
    if varlen is not None:
        extra_inputs, extra_scalars = varlen
        scalars.update(extra_scalars)
    o_shape = (b, s, hq, dv)
    scalars["stride_o_batch"], scalars["stride_o_head"], scalars["stride_o_seq"] = _bshd_strides(
        jax.ShapeDtypeStruct(o_shape, q.dtype)
    )
    got = _launch(
        fwd,
        inputs={"Q": q, "K": k, "V": v, **extra_inputs},
        outputs={
            "O": jax.ShapeDtypeStruct(o_shape, q.dtype),
            "LSE": jax.ShapeDtypeStruct((b, hq, s), jnp.float32),
        },
        scalars=scalars,
    )
    return got["O"], got["LSE"]


def _backward(q, k, v, out, lse, dout, scale, varlen=None):
    b, s, hq, dq = q.shape
    dv = v.shape[3]
    _, dq_launcher, dkdv_launcher = _launchers(dq, dv, _DTYPE_STR[jnp.dtype(q.dtype)])
    # delta = rowsum(dO * O) in fp32 from the stored O; reducing in low precision loses most of the accuracy.
    delta = jnp.sum(dout.astype(jnp.float32) * out.astype(jnp.float32), axis=-1)  # [B, S, H]
    delta = delta.transpose(0, 2, 1).reshape(b * hq, s)
    lse2 = lse.reshape(b * hq, s)

    scalars = _common_scalars(q, k, v, scale)
    scalars["stride_do_batch"], scalars["stride_do_head"], scalars["stride_do_seq"] = _bshd_strides(dout)
    inputs = {"Q": q, "K": k, "V": v, "DO": dout, "LSE": lse2, "Delta": delta}
    if varlen is not None:
        inputs.update(varlen[0])
        scalars.update(varlen[1])

    dq_shape = jax.ShapeDtypeStruct(q.shape, q.dtype)
    dq_scalars = dict(scalars)
    dq_scalars["stride_dq_batch"], dq_scalars["stride_dq_head"], dq_scalars["stride_dq_seq"] = _bshd_strides(q)
    grad_q = _launch(dq_launcher, inputs=inputs, outputs={"DQ": dq_shape}, scalars=dq_scalars)["DQ"]

    dk_shape = jax.ShapeDtypeStruct(k.shape, k.dtype)
    dv_shape = jax.ShapeDtypeStruct(v.shape, v.dtype)
    dkdv_scalars = dict(scalars)
    dkdv_scalars["stride_dk_batch"], dkdv_scalars["stride_dk_head"], dkdv_scalars["stride_dk_seq"] = _bshd_strides(k)
    dkdv_scalars["stride_dv_batch"], dkdv_scalars["stride_dv_head"], dkdv_scalars["stride_dv_seq"] = _bshd_strides(v)
    got = _launch(
        dkdv_launcher,
        inputs=inputs,
        outputs={"DK": dk_shape, "DV": dv_shape},
        scalars=dkdv_scalars,
    )
    return grad_q, got["DK"], got["DV"]


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4))
def _flash_attn(q, k, v, scale, residual_name):
    return _forward(q, k, v, scale)[0]


def _flash_attn_fwd(q, k, v, scale, residual_name):
    out, lse = _forward(q, k, v, scale)
    if residual_name:
        # The backward needs both. A remat policy that saves this name keeps them, so the forward kernel
        # is not re-run; saving only one of the two would still force the re-run.
        out_res = checkpoint_name(out, residual_name)
        lse = checkpoint_name(lse, residual_name)
    else:
        out_res = out
    return out, (q, k, v, out_res, lse)


def _flash_attn_bwd(scale, residual_name, residuals, dout):
    q, k, v, out, lse = residuals
    return _backward(q, k, v, out, lse, dout, scale)


_flash_attn.defvjp(_flash_attn_fwd, _flash_attn_bwd)


def flash_attn(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    scale: float | None = None,
    residual_name: str | None = None,
) -> jax.Array:
    """Causal attention ``softmax(scale * q k^T) v`` over ``[batch, seq, heads, dim]`` tensors.

    ``residual_name`` tags the output and the log-sum-exp the backward reads, for a
    ``jax.checkpoint`` policy that saves that name (MaxText uses ``"context"``).
    """
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    return _flash_attn(q, k, v, float(scale), residual_name)


@functools.partial(jax.custom_vjp, nondiff_argnums=(4, 5))
def _causal_flash_attn_varlen(q, k, v, cu_seqlens, scale, max_seqlen):
    return _causal_flash_attn_varlen_fwd(q, k, v, cu_seqlens, scale, max_seqlen)[0]


def _causal_flash_attn_varlen_fwd(q, k, v, cu_seqlens, scale, max_seqlen):
    varlen = _varlen_args(cu_seqlens, max_seqlen)
    out, lse = _forward(q[None], k[None], v[None], scale, varlen)
    return out[0], (q, k, v, out[0], lse, cu_seqlens)


def _causal_flash_attn_varlen_bwd(scale, max_seqlen, residuals, dout):
    q, k, v, out, lse, cu_seqlens = residuals
    varlen = _varlen_args(cu_seqlens, max_seqlen)
    dq, dk, dv = _backward(q[None], k[None], v[None], out[None], lse, dout[None], scale, varlen)
    return dq[0], dk[0], dv[0], None  # cu_seqlens is integer metadata: no cotangent


_causal_flash_attn_varlen.defvjp(_causal_flash_attn_varlen_fwd, _causal_flash_attn_varlen_bwd)


def causal_flash_attn_varlen(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    cu_seqlens: jax.Array,
    max_seqlen: int,
    *,
    scale: float | None = None,
) -> jax.Array:
    """Causal attention within each document of a packed ``[total_tokens, heads, dim]`` stream.

    ``cu_seqlens`` is int32 ``[num_docs + 1]``: document ``i`` is tokens ``cu_seqlens[i]:cu_seqlens[i+1]``,
    the first entry is 0 and the last is ``total_tokens``. Tokens never attend across a boundary. Unused
    slots may repeat ``total_tokens`` (empty documents), which keeps the array's shape static under jit.
    ``max_seqlen`` is a static upper bound on any document's length; it must be at least the longest document.
    """
    if q.ndim != 3:
        raise ValueError(f"causal_flash_attn_varlen: q, k, v must be [total_tokens, heads, dim], got {q.shape}")
    if cu_seqlens.dtype != jnp.int32 or cu_seqlens.ndim != 1:
        raise ValueError(
            "causal_flash_attn_varlen: cu_seqlens must be int32 [num_docs + 1], "
            f"got {cu_seqlens.dtype} {cu_seqlens.shape}"
        )
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    return _causal_flash_attn_varlen(q, k, v, cu_seqlens, float(scale), int(max_seqlen))
