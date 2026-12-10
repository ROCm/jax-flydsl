# `jax_flydsl.kernels`

FlyDSL device-kernel builders. **These are JAX-free**: a module here builds a
FlyDSL kernel and returns a `@flyc.jit` launcher; it never imports JAX. The JAX
wrappers live one level up in [`ops/`](../ops/README.md), under the same name.

## What is here

| Where | Kernels | Forked from |
| ----- | ------- | ----------- |
| `grouped_gemm/grouped_gemm_bf16.py` | Grouped NN (forward), NT (dgrad), variable-K (wgrad) | Primus-Turbo `ff4898e` |
| `grouped_gemm/grouped_gemm_mxfp8.py` | Grouped MXFP8 NT and wgrad; reads the `*_tuned.json` files next to it | Primus-Turbo |
| `grouped_gemm/glu_epilogue_helper.py` | The `silu(gate) * up` epilogue the MXFP8 GLU GEMM stores through | Primus-Turbo |
| `grouped_gemm/scatter_epilogue.py` | The row-scatter store of the grouped bf16 NN/NT GEMMs (a `StoreCBf16` subclass) | local |
| `grouped_gemm/grouped_blocks.py` | Block scheduling shared by the grouped kernels | Primus-Turbo |
| `quantize/quantize_mxfp8.py` | MXFP8 quantization (row + column, grouped) | Primus-Turbo |
| `quantize/mxfp8_glu_quant_kernel.py` | GLU fused into the MXFP8 quantizer, for the down projection | Primus-Turbo |
| `attention/` | Causal flash attention, forward and backward (gfx950): 13 files, bundled | ROCm/FlyDSL `2921a31a` |
| `gemm_bf16.py` | Dense bf16 GEMM tiles (shared with `grouped_gemm_bf16`) and the dense launchers | Primus-Turbo `ff4898e` |
| `swiglu.py` | SwiGLU forward and backward | Primus-Turbo |
| `gemm_helper.py`, `prims.py` | Shared MFMA, LDS and scheduling helpers | Primus-Turbo |
| `buffer_ops.py` | Buffer-resource loads/stores; public, use it when porting a kernel | FlyDSL |

Each file records its exact origin and local changes in its header.

The kernels are a fork, not a mirror: they are not re-synced on a schedule. A
kernel is updated when it breaks on a new FlyDSL release, when upstream ships a
fix or speedup that is needed, or when a new kernel is ported.

`attention/` holds ROCm/FlyDSL's gfx950 attention kernels, vendored with their import paths changed and
unused code removed ([`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)), because the FlyDSL wheel does
not ship them; to update, vendor the same files from a newer FlyDSL commit.

`buffer_ops.py` is vendored rather than imported: `flydsl.expr.buffer_ops`
shipped in the wheel through 0.2.4, and 0.3.0 moved it into the kernels tree.

## Compiler dependency

Everything here imports the `flydsl` compiler wheel at module load. Tests guard
with `pytest.importorskip`. The supported version range is in `pyproject.toml`.

## Tuned configs

Only `grouped_gemm_mxfp8.py` consults offline-tuned configs, from
`grouped_gemm/grouped_gemm_mxfp8_tuned.json` keyed by `"K,G,N"` (exact match; M is not in the
key, since it is ragged). The table holds the gate/up and down shapes of Qwen3-30B, Mixtral-8x7B
and DeepSeek-V3 (`benchmarks/model_shapes.py`), tuned on MI355X at one synthetic token count.
An explicit `cfg` argument or `FLYDSL_NT_CFG="BLOCK_M,GROUP_M,num_xcd,group_n"` overrides it;
a shape not in the table silently uses the default `(256, 4, 4, 0)`. Regenerate or add shapes
with `python -m benchmarks.tune_grouped_gemm_mxfp8`. The gain over the default has not been
measured end to end.

The MXFP8 wgrad kernel looks for `grouped_gemm_mxfp8_wgrad_tuned.json` the same way
(override: `FLYDSL_WG_CFG`; default 256x256). None ships, because tuning found nothing faster
than the default; `python -m benchmarks.tune_grouped_gemm_mxfp8_wgrad` writes one.
Every other kernel takes the tiles its op passes.
