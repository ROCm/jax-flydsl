# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 The jax-flydsl Authors.
"""Model shape definitions for MoE grouped GEMM autotuning.

Each model defines (K, G, N) shapes for the NT kernel forward pass:
  gate_up: K=hidden_size, N=moe_intermediate_size*2 (SwiGLU), G=num_experts
  down:    K=moe_intermediate_size, N=hidden_size, G=num_experts
"""

from __future__ import annotations

from typing import NamedTuple


class MoEShape(NamedTuple):
    K: int  # contraction dimension
    G: int  # number of experts
    N: int  # output features (must be multiple of 256)
    label: str


# Qwen3-30B-A3B (128 experts, top-8)
QWEN3_30B = [
    MoEShape(K=2048, G=128, N=1536, label="qwen3-30b-gate_up"),
    MoEShape(K=768, G=128, N=2048, label="qwen3-30b-down"),
]

# Mixtral 8x7B (8 experts, top-2)
MIXTRAL_8x7B = [
    MoEShape(K=4096, G=8, N=14336, label="mixtral-gate_up"),
    MoEShape(K=14336, G=8, N=4096, label="mixtral-down"),
]

# DeepSeek-V3 671B (256 experts, top-8)
DEEPSEEK_V3 = [
    MoEShape(K=7168, G=256, N=4096, label="dsv3-gate_up"),
    MoEShape(K=2048, G=256, N=7168, label="dsv3-down"),
]

ALL_MODELS = {
    "qwen3": QWEN3_30B,
    "mixtral": MIXTRAL_8x7B,
    "deepseek-v3": DEEPSEEK_V3,
}
