# `jax_flydsl.ops`

JAX ops for MoE training, backed by FlyDSL kernels. They work inside `jax.jit`, need no
setup beyond `import jax_flydsl`, and run on **gfx950 (MI355X)**; the compute ops are
differentiable.

## Operators

Every op takes and returns JAX arrays and works under `jit`, `lax.scan`, `jax.checkpoint` and
`shard_map` (each device runs it on its own shard). "Grad" means it carries a `custom_vjp`, so
`jax.grad` works through it. `jax.vmap` works too, as a loop: one launch per batch element. Shape
and dtype rules are checked when the op is called and raise `ValueError`; the rules below are the
ones a call is rejected for.

| Op | What it computes | Inputs → output | Shape rules | Grad |
|---|---|---|---|---|
| `grouped_gemm_bf16(a, w, offsets)` | For each expert `g`: `a[rows_g] @ w[g]`, like `jax.lax.ragged_dot`. One launch for all experts | `a [M,K]`, `w [G,K,N]` bf16, `offsets [G+1]` int32 → `[M,N]` bf16 | `K`, `N` multiples of 64 and at least 128 | `a`, `w` |
| `grouped_gemm_mxfp8(a, w, offsets)` | The same, with both operands quantized to MXFP8 inside (E4M3 forward, E5M2 gradients) | `a [M,K]`, `w [G,K,N]` bf16 or fp16, `offsets` → `[M,N]`, same dtype | `K`, `N` multiples of 128 and at least 256 | `a`, `w` |
| `swiglu(x, scale=None)` | `silu(clamp(gate)) * clamp(up) * scale`, with `gate` the first half of `x`'s last axis and `up` the second; both clamped to ±10 | `x [M,2I]` bf16, `scale [M]` float32 (optional) → `[M,I]` bf16 | `M` a multiple of 256, `I` a multiple of 8 | `x`, `scale` |
| `gemm_bf16(a, b)` | `a @ b.T` (not `jnp.dot`'s `a @ b`). `gemm_bf16_nn(a, b)` is `a @ b`, `gemm_bf16_tn(a, b)` is `a.T @ b`, `gemm_bf16_nt` is `gemm_bf16` | `a [M,K]`, `b [N,K]` bf16 → `[M,N]` bf16 | `K` a multiple of 64 and at least 128. Under `grad`, `M` and `N` too: the backward contracts over them | `a`, `b` |
| `flash_attn(q, k, v)` | Causal `softmax(scale * q kᵀ) v` | `q [B,S,Hq,Dqk]`, `k [B,S,Hkv,Dqk]`, `v [B,S,Hkv,Dv]` bf16 or fp16 → `[B,S,Hq,Dv]` | `Hq` a multiple of `Hkv`; head dims multiples of 8 | `q`, `k`, `v` |
| `causal_flash_attn_varlen(q, k, v, cu_seqlens, max_seqlen)` | The same within each document of a packed stream | `q [T,Hq,Dqk]`, `k [T,Hkv,Dqk]`, `v [T,Hkv,Dv]`, `cu_seqlens [docs+1]` int32 → `[T,Hq,Dv]` | as above | `q`, `k`, `v` |
| `quantize_mxfp8_grouped(x, offsets)` | Quantizes `x` to MXFP8 twice, per expert: blocks of 32 along `N`, and along `M` (transposed). Each expert's rows are padded | `x [M,N]` bf16 or fp16 → a dict: `row`, `row_scale`, `row_offsets`, `row_sizes` and the same four with `col` | `N` a multiple of 32 | no |
| `quantize_mxfp8_weights(w)` | Both orientations of expert weights, for the forward and the data gradient | `w [G,K,N]` → `(row [G,N,K], row_scale, col [G,K,N], col_scale)`, scales packed into int32 | `K` a multiple of 32 | no |
| `quantize_mxfp8(x)` | Quantizes a 2-D tensor along its last axis. The low-level piece the weight quantizer builds on | `x [free, contract]` → `(fp8, packed scale)` | `contract` a multiple of 32 | no |
| `dequantize_mxfp8(q, scale)` | The inverse, to float32. For checking | `q [free, contract]`, packed scale → float32 | | no |

- **Where they run.** Everything here needs **gfx950 (MI355X)**.
- **Which have benchmark scripts.** The grouped GEMMs (against TransformerEngine's CK grouped GEMM and
  XLA's `ragged_dot`) and flash attention (against plain XLA attention); see
  [`benchmarks/`](../../benchmarks/README.md). The rest have correctness tests only.
- **The fused MoE MLP functions** (`grouped_gemm_mxfp8_gate_up`, `_glu`, `grouped_glu_down_mxfp8`,
  `pack_glu_columns`, ...) are described under *Fused MoE MLP* below.
- **A MoE layer** is `grouped_gemm_*` → `swiglu` → `grouped_gemm_*`, with routing in between; the
  recipe is under *From a router*.

## Using SwiGLU, the dense GEMM and the quantizers

These are plain tensor ops with no routing. The functions below are
[`examples/operator_usage.py`](../../examples/operator_usage.py); the tests run them against float32
math, so they cannot drift from the code.

```python
import jax.numpy as jnp
from jax_flydsl.ops import (
    dequantize_mxfp8,
    gemm_bf16,
    gemm_bf16_nn,
    gemm_bf16_tn,
    quantize_mxfp8_grouped,
    quantize_mxfp8_weights,
    swiglu,
)
```

**A SwiGLU MLP block.** `swiglu` takes the fused `[gate ‖ up]` output of a first GEMM and returns the
activated half, so a block is GEMM, `swiglu`, GEMM. A router weight can ride along as `probs`
(float32, one per row); it is folded into the kernel, and its gradient comes back too.

```python
def mlp(x, w_gate_up, w_down, probs=None):
    """x [M, D], w_gate_up [2*I, D], w_down [D, I] -> [M, D]. Weights are stored [out, in]."""
    h = gemm_bf16(x, w_gate_up)  # [M, 2I]: x @ w_gate_up.T
    act = swiglu(h, probs)  # [M, I]: silu(gate) * up, times probs[m] if given
    return gemm_bf16(act, w_down)  # [M, D]
```

`M` must be a multiple of 256 and `I` of 8; the GEMMs need `K` a multiple of 64 and at least 128,
and under `grad` that holds for `M` and `N` as well.

**The dense GEMM's three layouts.** `gemm_bf16(a, w)` is `a @ w.T`, the layout of a linear layer's
weight stored `[out, in]`. It is *not* `jnp.dot(a, w)`; `gemm_bf16_nn` is that. `gemm_bf16_tn` is the
layout the weight gradient needs.

```python
def dense_layouts(a, w, b, a_t):
    """The same GEMM in the three layouts. a [M, K], w [N, K], b [K, N], a_t [K, M]."""
    c_nt = gemm_bf16(a, w)  # a @ w.T: the layout of a linear layer's weight
    c_nn = gemm_bf16_nn(a, b)  # a @ b
    c_tn = gemm_bf16_tn(a_t, b)  # a_t.T @ b
    return c_nt, c_nn, c_tn
```

**The MXFP8 quantizers.** You rarely call these yourself: `grouped_gemm_mxfp8` quantizes inside. Call
them to get the quantized operands, to feed `grouped_gemm_mxfp8_nt` and `_wgrad`, or to build your own
pipeline.

```python
def quantize_roundtrip(x, offsets, w):
    """x [M, N] tokens stacked by expert, offsets [G + 1], w [G, K, N] expert weights."""
    # Activations: a dict in a padded per-expert layout, blocked along N (row) and along M (col).
    q = quantize_mxfp8_grouped(x, offsets)
    deq = dequantize_mxfp8(q["row"], q["row_scale"])  # float32, in the padded layout
    start = q["row_offsets"]  # where each expert's rows begin in that layout
    experts = [deq[start[g] : start[g] + (offsets[g + 1] - offsets[g])] for g in range(len(offsets) - 1)]

    # Weights: both orientations, scales packed into int32 words.
    row, row_scale, col, col_scale = quantize_mxfp8_weights(w)
    g, k, n = w.shape
    w_col = dequantize_mxfp8(col.reshape(g * k, n), col_scale).reshape(g, k, n)  # w itself
    w_row = dequantize_mxfp8(row.reshape(g * n, k), row_scale).reshape(g, n, k)  # w transposed
    return experts, w_col, w_row
```

Things the quantizers do that are easy to miss:

- The grouped quantizer's outputs are in a **padded** layout. Expert `g`'s rows start at
  `row_offsets[g]`, not at `offsets[g]`, and the rows between experts hold whatever was there before.
- Scales are E8M0 bytes packed four to an `int32`. `dequantize_mxfp8` reads them; to see the bytes, import
  `scale_bytes` from `jax_flydsl.ops.quantize_mxfp8`.
- The round trip is lossy: one power-of-two scale per 32 elements of E4M3 costs a few percent.
- `row` is blocked along the feature axis and feeds the forward and data-gradient GEMMs; `col` is blocked
  along the tokens and feeds the weight gradient, which contracts over them.

## Plug in the grouped GEMM

### Replacing `jax.lax.ragged_dot`

Both grouped GEMMs take `ragged_dot`'s arguments, with the group sizes turned into offsets, and
return the same results and gradients: within bf16 rounding for bf16, within a few percent for MXFP8.

```python
from jax_flydsl.ops import grouped_gemm_bf16   # or grouped_gemm_mxfp8

offsets = jnp.concatenate([jnp.zeros(1, jnp.int32), jnp.cumsum(group_sizes, dtype=jnp.int32)])
y = grouped_gemm_bf16(x, w, offsets)            # == jax.lax.ragged_dot(x, w, group_sizes)
```

### From a router

If you route tokens yourself, sort the `(token, slot)` rows by expert, call the
op, and undo the sort:

```python
def expert_matmul(x, expert_ids, w, gemm=grouped_gemm_bf16):
    """x [T, K], expert_ids [T, topk] int32, w [G, K, N]  ->  [T, topk, N]."""
    t, topk = expert_ids.shape
    flat = expert_ids.reshape(-1)
    order = jnp.argsort(flat)                    # sort (token, slot) rows by expert
    a = jnp.take(x, order // topk, axis=0)       # [T*topk, K], grouped by expert
    sizes = jnp.bincount(flat, length=w.shape[0])
    offsets = jnp.concatenate([jnp.zeros(1, jnp.int32), jnp.cumsum(sizes, dtype=jnp.int32)])
    y = gemm(a, w, offsets)                      # [T*topk, N]
    return jnp.zeros_like(y).at[order].set(y).reshape(t, topk, -1)
```

A SwiGLU expert MLP is this called twice with `swiglu` in between: `w_gate_up`
`[G, hidden, 2*ffn]` gives `[M, 2*ffn]` (gate in the first half, up in the
second), `swiglu` maps that to `[M, ffn]`, and `w_down` `[G, ffn, hidden]` maps
back. The fused MXFP8 MLP functions below do the same with less quantization.

### The contract

| Argument | Shape | Meaning |
|---|---|---|
| `a` | `[M, K]` | Routed tokens **sorted by expert**: expert 0's rows, then expert 1's, ... |
| `w` | `[G, K, N]` | One `[K, N]` weight per expert: `out[rows_g] = a[rows_g] @ w[g]` |
| `offsets` | `[G + 1]` int | `offsets[g]` is expert `g`'s first row |

- `offsets` is read on the GPU, so it can come straight from the router inside
  `jax.jit`: shapes stay static, routing only changes its contents, and there is
  no host sync. Experts with no tokens are fine.
- Rows outside `[offsets[0], offsets[-1])`, such as a capacity-padded tail, come
  back as zeros, and so do their gradients. The single-direction bf16 ops can skip
  that pass over the output with `zero_outside_groups=False`; those rows then hold
  arbitrary data (NaN included), so mask them with `jnp.where`, not a multiply.
- Offsets must be integers and non-decreasing within `[0, M]`. Their values cannot
  be checked at trace time, so out-of-range values are clamped on the device: bad
  offsets give wrong groups, never an out-of-bounds access.
- bf16: `K` and `N` multiples of 64 and at least 128. MXFP8: multiples of 128 and at
  least 256. Both are contracted somewhere in the backward.
- MXFP8 quantizes activations and weights to E4M3 and gradients to E5M2, so
  expect a few percent of error against bf16. Shapes listed in
  `kernels/grouped_gemm/grouped_gemm_mxfp8_tuned.json` (Qwen3-30B, Mixtral-8x7B, DeepSeek-V3)
  use tuned tiles; others use defaults. Tune new ones with
  `python -m benchmarks.tune_grouped_gemm_mxfp8`.
- A new `M` (token count) retraces and, for the bf16 op, compiles a new kernel the
  first time it is seen. Pad `M` to a few fixed sizes to keep that bounded.

### Fused MoE MLP (MXFP8)

Calling `grouped_gemm_mxfp8` once per projection quantizes the same tokens more
than once and writes the full gate/up activation to memory. These functions do
less of both. All are exported from `jax_flydsl.ops`:

| Function | What it does |
|---|---|
| `grouped_gemm_mxfp8_gate_up(a, w_gate, w_up, offsets)` | Gate and up projections from one quantization of `a`. Weights `[G, K, I]` each |
| `grouped_gemm_mxfp8_glu(a, w_packed, offsets, clamp_limit=None)` | `silu(gate) * up` in the GEMM's store: returns `[M, I]`, never writes `[M, 2I]` |
| `pack_glu_columns(w_gate, w_up)` / `unpack_glu_columns` | Interleave gate and up in 128-column tiles, the order `_glu` reads; done once, when the weight is created |
| `grouped_glu_down_mxfp8(l1, w_down, offsets, clamp_limit=None)` | Down projection of `glu(l1)`, with `l1` `[M, 2I]` as `[gate ‖ up]` halves and `w_down` `[G, I, N]`. The GLU runs inside the MXFP8 quantizer |
| `glu_quantize_mxfp8(l1, probs, offsets, activation="silu", clamp_limit=None)` | The quantizer behind it: applies the GLU (`"silu"` or `"gelu"`; anything else raises) and quantizes the result both ways |
| `grouped_gemm_mxfp8_nt_glu(...)` | The single-direction kernel under `_glu`: the NT GEMM with the GLU epilogue, on already-quantized operands |

`clamp_limit` is DeepSeek's optional activation bound. `grouped_gemm_mxfp8_gate_up`,
`_glu` and `grouped_glu_down_mxfp8` are differentiable and take the same `offsets` as
`grouped_gemm_mxfp8`.

### Single-direction kernels

The differentiable ops are built from these, which are public for custom
backward passes and benchmarks:

| Function | Computes | Pass |
|---|---|---|
| `grouped_gemm_bf16_nn(a, w, offsets)` | `a[rows_g] @ w[g]`, `w` `[G, K, N]` | forward |
| `grouped_gemm_bf16_nt(a, w, offsets)` | `a[rows_g] @ w[g].T`, `w` `[G, N, K]` | dgrad |
| `grouped_gemm_bf16_wgrad(a, b, offsets, group_sizes=None)` | `a[rows_g].T @ b[rows_g]` per expert | wgrad |
| `grouped_gemm_mxfp8_nt`, `grouped_gemm_mxfp8_wgrad` | the same on operands already quantized by `quantize_mxfp8_grouped` / `quantize_mxfp8_weights` | forward and dgrad, wgrad |

`grouped_gemm_bf16_nn(..., row_index=idx)` and `grouped_gemm_bf16_wgrad(..., a_row_index=idx)` gather the A
rows inside the kernel: `a` is then an `[R, K]` source and row `r` of the operand is `a[idx[r]]`, zeros for an
index outside `[0, R)`. The result is bitwise equal to gathering first, without the gathered `[M, K]` copy. For an
MoE dispatch, where `idx` maps expert rows to token rows, this replaces the gather before the up projection and its
re-read in the up projection's weight gradient. Neither has a VJP: they are building blocks for a custom backward,
and `grouped_gemm_bf16` itself takes no index.

`grouped_gemm_bf16_wgrad_accum(a, b, offsets, acc, layer, round_bf16=...)` runs the weight gradient with a store that
adds it into layer `layer` of a float32 accumulator `acc` `[L, G, OUT_M, OUT_N]` (or two column halves of it), so
gradients summed over layers or microbatches need no bf16 gradient, float32 add or update-slice in between. `mode`
is `"init"` (store), `"accum"` (add, the default) or `"final"` (return `bf16(acc[layer] + dw)`). The accumulator is
updated in place: donate it to the enclosing `jax.jit` or carry it through a `lax.scan`, or XLA copies all of it on
every call. `round_bf16=True` rounds `dw` to bf16 first, which makes the result bit-identical to
`grouped_gemm_bf16_wgrad` plus a float32 add; it has no default. Not differentiable.

`grouped_gemm_bf16_nn_scatter(a, w, offsets, dst_row, row_scale=None, dst=None, dst_rows=None, store_c="all", zero_outside_groups=True)` and
`grouped_gemm_bf16_nt_scatter(...)` (same arguments, `w` `[G, N, K]`) compute `grouped_gemm_bf16_nn` / `_nt` and, in
the same store, write rows of the result to a second buffer `dst` `[Q, N]`. In an MoE layer this is the combine after
the down projection, or the dispatch backward after the up projection's dgrad, for tokens with a single kept slot:
top-1 models, or top-k under expert parallelism, where many tokens keep one local slot. On one device with every
expert local and top-k > 1, no token has a single slot and nothing is scattered. Returns `(C, dst)`.

| Item | Contract |
|---|---|
| Scattered value | `dst[dst_row[r]] = bf16(f32(C[r]) * row_scale[r] + 0.0)` for each row `r` inside the groups; `C[r]` is the bf16 row the plain op returns; without `row_scale` it is `C[r]` with `-0.0` made `+0.0` |
| `dst_row` | `[M]` integer. Outside `[0, Q)` (negative, `>= Q`, any width): not scattered. In-range entries must be distinct (unchecked); a duplicate gives an undefined `dst` row |
| `row_scale` | `[M]` float32 or None |
| `dst=None` | needs `dst_rows=Q`, a static int (each Q compiles its own kernel); a zero buffer is used, so unscattered rows are 0 |
| `dst` given | `[Q, N]` bf16, updated in place (aliased); rows nobody scatters to keep their values. Donate it or carry it through a `lax.scan`, or XLA copies it first; under `jax.vmap` each batch element updates its own copy |
| `store_c="all"` | C as the plain op returns it: zero outside the groups unless `zero_outside_groups=False` |
| `store_c="unscattered"` | only C rows inside the groups that are not scattered are defined |
| `store_c="none"` | C is not stored; returned as None |
| Shapes | bf16 only; N a multiple of 256; K as for the plain ops; `Q * N * 2 < 2**31` bytes |
| Gradient | none: `jax.grad` through either op raises |

## Attention

```python
from jax_flydsl.ops import flash_attn, causal_flash_attn_varlen

o = flash_attn(q, k, v)                                   # [B, S, Hq, Dv]
o = causal_flash_attn_varlen(q, k, v, cu_seqlens, max_seqlen)   # packed [T, Hq, Dv]
```

| Argument | Shape | Notes |
|---|---|---|
| `q` | `[B, S, Hq, Dqk]` | bf16 or fp16 |
| `k` | `[B, S, Hkv, Dqk]` | `Hq` a multiple of `Hkv` (grouped-query attention) |
| `v` | `[B, S, Hkv, Dv]` | `Dv` may differ from `Dqk` (DeepSeek MLA: 192 and 128) |
| `scale` | float | default `1/sqrt(Dqk)`; pass `1.0` if `q` is already scaled |
| `residual_name` | str | `flash_attn` only: tags the output and log-sum-exp for a `jax.checkpoint` policy that saves that name, so remat does not re-run the forward (MaxText uses `"context"`) |

`causal_flash_attn_varlen` takes `[T, H, D]` tensors with several documents packed into one stream:
`cu_seqlens` is int32 `[num_docs + 1]` (first entry 0, last `T`; unused slots may repeat `T`), and
`max_seqlen` is a static bound on any document's length. No token attends across a boundary.

- The layout stays `BSHD`: the kernel takes strides, so nothing is transposed. Head dims must be
  multiples of 8.
- Causal, full rows, self-attention. The kernel has window, dropout and paged-KV parameters, but
  the ops do not expose them; there is **no sliding window yet**.
- Runs on **gfx950** only; other architectures raise `RuntimeError`.
- Accuracy at DeepSeek-V3's MLA shapes (128 heads, `Dqk` 192, `Dv` 128, 4096 tokens) against fp32:
  0.2% on the output and 0.24% on the gradients, about the bf16 rounding floor
  (`tests/kernels/test_flash_attn_realshape.py`).
- The kernels are ROCm/FlyDSL's gfx950 attention kernels, vendored in `jax_flydsl/kernels/attention/`
  (see `jax_flydsl/THIRD_PARTY_NOTICES.md`).

## Layout of this package

| Module | Exports |
| ------ | ------- |
| `grouped_gemm_bf16.py` | `grouped_gemm_bf16`, `_nt`, `_nn`, `_wgrad` |
| `grouped_gemm_mxfp8.py` | `grouped_gemm_mxfp8`, `_nt`, `_wgrad`, and the fused-MLP functions below |
| `glu_mlp.py`, `glu_quant.py` | `grouped_glu_down_mxfp8`, `glu_quantize_mxfp8` |
| `quantize_mxfp8.py` | `quantize_mxfp8`, `quantize_mxfp8_grouped`, `quantize_mxfp8_weights`, `dequantize_mxfp8` |
| `gemm_bf16.py` | `gemm_bf16`, `_nt`, `_nn`, `_tn` |
| `swiglu.py` | `swiglu`, `swiglu_forward`, `swiglu_backward` |
| `flash_attn.py` | `flash_attn`, `causal_flash_attn_varlen` (kernels in `../kernels/attention/`) |
| `_ragged.py` | Internal ragged-shape helpers; not exported |

Names follow `<op>_<dtype>[_<variant>]`, except the fused-MLP and attention ops. The plain name
is the differentiable op; a suffix names one direction it is built from. Each module holds one op with both
directions and the `custom_vjp` binding them, and shares its name with the kernel
module in [`kernels/`](../kernels/README.md).

## Tests

One file per op under `tests/kernels/`, mostly `test_<module>.py`;
`test_grouped_gemm_mxfp8_vjp.py` holds the MXFP8 gradient tests, and
`test_mxfp8_glu_gemm.py` and `test_glu_quant.py` the fused MLP pieces. They are
marked `integration` and skipped without the FlyDSL compiler wheel:

```bash
pytest tests/kernels -m integration -v
```
