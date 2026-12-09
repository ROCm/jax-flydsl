# SPDX-License-Identifier: Apache-2.0
"""JAX ops built on FlyDSL kernels: the MoE training building blocks.

Each op is a ``custom_vjp`` with its forward and backward kernels in one module.
The plain name (``grouped_gemm_bf16``) is the differentiable op a model calls;
suffixed names (``_nt``, ``_nn``, ``_wgrad``, ``_forward``, ``_backward``) are the
single-direction kernels it is built from. Names follow ``<op>_<dtype>[_<variant>]``,
except the fused MoE-MLP functions (``pack_glu_columns``, ``glu_quantize_mxfp8``,
``grouped_glu_down_mxfp8``) and the attention ops (``flash_attn``,
``causal_flash_attn_varlen``). The FlyDSL device kernels live in ``jax_flydsl.kernels`` and stay JAX-free.

    from jax_flydsl.ops import grouped_gemm_bf16, grouped_gemm_mxfp8, swiglu
"""

__all__ = [
    "gemm_bf16",
    "gemm_bf16_nt",
    "gemm_bf16_nn",
    "gemm_bf16_tn",
    "grouped_gemm_bf16",
    "grouped_gemm_bf16_nt",
    "grouped_gemm_bf16_nn",
    "grouped_gemm_bf16_nt_scatter",
    "grouped_gemm_bf16_nn_scatter",
    "grouped_gemm_bf16_wgrad",
    "grouped_gemm_bf16_wgrad_accum",
    "grouped_gemm_mxfp8",
    "grouped_gemm_mxfp8_nt",
    "grouped_gemm_mxfp8_wgrad",
    "grouped_gemm_mxfp8_nt_glu",
    "grouped_gemm_mxfp8_gate_up",
    "grouped_gemm_mxfp8_glu",
    "pack_glu_columns",
    "unpack_glu_columns",
    "glu_quantize_mxfp8",
    "grouped_glu_down_mxfp8",
    "flash_attn",
    "causal_flash_attn_varlen",
    "swiglu",
    "swiglu_forward",
    "swiglu_backward",
    "quantize_mxfp8_grouped",
    "quantize_mxfp8",
    "quantize_mxfp8_weights",
    "dequantize_mxfp8",
]

from jax_flydsl.ops.flash_attn import causal_flash_attn_varlen, flash_attn
from jax_flydsl.ops.gemm_bf16 import (
    gemm_bf16,
    gemm_bf16_nn,
    gemm_bf16_nt,
    gemm_bf16_tn,
)
from jax_flydsl.ops.grouped_gemm_bf16 import (
    grouped_gemm_bf16,
    grouped_gemm_bf16_nn,
    grouped_gemm_bf16_nn_scatter,
    grouped_gemm_bf16_nt,
    grouped_gemm_bf16_nt_scatter,
    grouped_gemm_bf16_wgrad,
    grouped_gemm_bf16_wgrad_accum,
)
from jax_flydsl.ops.glu_mlp import grouped_glu_down_mxfp8
from jax_flydsl.ops.glu_quant import glu_quantize_mxfp8
from jax_flydsl.ops.grouped_gemm_mxfp8 import (
    grouped_gemm_mxfp8,
    grouped_gemm_mxfp8_gate_up,
    grouped_gemm_mxfp8_glu,
    grouped_gemm_mxfp8_nt,
    grouped_gemm_mxfp8_nt_glu,
    grouped_gemm_mxfp8_wgrad,
    pack_glu_columns,
    unpack_glu_columns,
)
from jax_flydsl.ops.quantize_mxfp8 import (
    dequantize_mxfp8,
    quantize_mxfp8_grouped,
    quantize_mxfp8,
    quantize_mxfp8_weights,
)
from jax_flydsl.ops.swiglu import swiglu, swiglu_backward, swiglu_forward
