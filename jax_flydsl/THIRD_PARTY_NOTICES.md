# Third-party notices

jax-flydsl is licensed under the Apache License 2.0 (`LICENSE`). The bridge (`flydsl_call`, the adapter, the C
trampoline), the JAX ops, the tests, the benchmarks and the examples are original to this project. The FlyDSL
device kernels under `jax_flydsl/kernels/` come from the projects below. Each such file keeps its original SPDX
identifier and copyright notices, and says in its header where it came from and what was changed.

- **Vendored**: copied in with only mechanical changes (import paths, removing code nothing here uses).
- **Forked**: copied in and then changed in substance (host code replaced, epilogues added, fixes applied).

"Commit not recorded" means the fork point was not written down when the file was copied in.

AOTriton's license text is in `jax_flydsl/licenses/`.

## ROCm/FlyDSL (vendored)

Apache-2.0, Copyright 2025 FlyDSL Project Contributors. <https://github.com/ROCm/FlyDSL>
License text: the Apache-2.0 text in the root `LICENSE`.

| Local path | Upstream path | Commit | Changes |
|---|---|---|---|
| `kernels/attention/` (12 modules) | `kernels/attention/{abi,common,dispatch,flash_attn_gfx950,flash_attn_gfx950_config,flash_attn_gfx950_dq,flash_attn_gfx950_dkdv,flash_attn_gfx950_helpers,flash_attn_utils,philox}.py`, `kernels/common/{kernels_common,utils}.py` | `2921a31a` | Import paths changed (the two upstream folders are merged into one package). Code the flash-attention builders never reach removed: the generic, paged and FP8 variants in `flash_attn_utils`, all of `common/mem_ops.py`, and unused helpers elsewhere. To update, vendor the same files from a newer FlyDSL commit, repeat the rename, and remove what is unused again. |
| `kernels/buffer_ops.py` | `kernels/common/buffer_ops.py` | `2921a31a` | One copy, shared by every kernel here. Example import path changed; unused `BufferResourceDescriptor` removed. |

## AMD-AGI/Primus-Turbo (forked)

Files under `primus_turbo/flydsl/`. Each carries `SPDX-License-Identifier: Apache-2.0`, "Copyright (c) 2025
Advanced Micro Devices, Inc." (2026 for the GLU files), "Copyright (c) 2025 FlyDSL Project Contributors", and
"Adapted from FlyDSL ... Modified by the Primus-Turbo team". Primus-Turbo's own `LICENSE` says its
FlyDSL-derived files stay Apache-2.0 instead of the MIT license that covers the rest of that repository, and
each file used here carries the Apache-2.0 header itself. Nothing from the MIT part is included.
<https://github.com/AMD-AGI/Primus-Turbo>
License text: the Apache-2.0 text in the root `LICENSE` (identical to Primus-Turbo's `LICENSE-APACHE`).

Where an upstream file had torch host code (wrappers, output allocation, streams, per-shape caches) it was
dropped, because `flydsl_call` owns allocation, the stream and the compile cache. Several files also had code no op
here uses removed. Each file's header lists its own changes; the table summarises them.

| Local path (under `kernels/`) | Upstream path (under `primus_turbo/flydsl/`) | Commit | Other changes |
|---|---|---|---|
| `grouped_gemm/grouped_gemm_bf16.py` | `grouped_gemm/grouped_gemm_bf16_kernel.py` (gfx950 path) | `ff4898e` | Launcher buffer parameters annotated `fx.Tensor`; NT/NN compiles cached; persistent `cap_cu` grid not supported; `nt_vmcnt` outside 0..3 rejected; variable-K dispatch ranking limited to 64 groups (wrong results above); gathered-A NN and variable-K variants added; variable-K `epilogue` hook and the float32 accumulate kernel (`_compile_grouped_bf16_wgrad_accum`) added; NN/NT row-scatter kernels (`_compile_grouped_bf16_scatter`) added. |
| `gemm_bf16.py` | `gemm/gemm_bf16_kernel.py` | `ff4898e` | `gemm_bf16_tn_tile` passes `n_tail` through; dense launchers added; `nt_vmcnt` outside 0..3 rejected; Primus-Turbo `0cec90ff4` (#724) b0 lgkmcnt drain applied by hand; NN tile takes per-row A offsets (`a_gather`); NT and NN tiles take a `store_factory` that replaces `StoreCBf16`. |
| `gemm_helper.py` | `utils/gemm_helper.py` | `ff4898e` | `StoreCPerTensor.store_swiglu` (GLU epilogue store) added. |
| `prims.py` | `utils/prims.py` | `ff4898e` | Imports only, so this one is vendored. |
| `grouped_gemm/grouped_gemm_mxfp8.py` | `grouped_gemm/mxfp8_grouped_kernel.py` (since renamed `grouped_gemm_mxfp8_kernel.py`) | not recorded | First-call autotune race dropped (default tile used); scale-preshuffle workspace sizing moved to `nt_workspace` / `wgrad_workspace`; `glu_pair` epilogue; Primus-Turbo `a5b469f`'s K == 256 LDS-race fix applied by hand. |
| `grouped_gemm/grouped_blocks.py` | `grouped_gemm/gemm_fp8_grouped_kernel.py` (since renamed `grouped_gemm_fp8_kernel.py`) | not recorded | Partial extraction: five functions, verbatim. |
| `quantize/quantize_mxfp8.py` | `quantization/mxfp8_quant_flydsl.py` | not recorded | `in_elt` maps NumPy/JAX dtypes; the dense `compile_qdual` builder removed. |
| `quantize/mxfp8_glu_quant_kernel.py` | `grouped_gemm/grouped_gemm_mxfp8_glu_kernel.py` | not recorded | Forward GLU epilogue only; input element type is a builder parameter. See the file header. |
| `grouped_gemm/glu_epilogue_helper.py` | `utils/gemm_epilogue_helper.py` | not recorded | GLU value helpers only. |
| `swiglu.py` | matches `utils/swiglu_kernel.py` (an older version) | not recorded | Autotune entry points removed. The match is by kernel parameter names, constants and builder signatures; upstream has since added activation and bias parameters. |

`grouped_gemm/scatter_epilogue.py` is local code (jax-flydsl header), not a fork, but it subclasses the forked
`StoreCBf16` from `gemm_helper.py` and follows its band-store layout.

## ROCm/aotriton

MIT, Copyright (C) 2024-2025 Advanced Micro Devices, Inc. <https://github.com/ROCm/aotriton>
License text: `licenses/AOTriton-LICENSE`.

Nothing is taken from AOTriton directly. The headers of `kernels/attention/common.py`, `flash_attn_gfx950.py`,
`flash_attn_gfx950_dq.py` and `flash_attn_gfx950_dkdv.py` say these FlyDSL kernels are ports of AOTriton's
kernels (for example `fmha_common_gfx1201.py`, `bwd_kernel_dq`, `bwd_kernel_dk_dv`). FlyDSL distributes them
under Apache-2.0. The AOTriton notice is included here so that it travels with them.

## Installed, not bundled

`flydsl` (Apache-2.0), `jax` and `jaxlib` (Apache-2.0) and `torch` (BSD-style) are installed as dependencies and
not redistributed in this repository.
