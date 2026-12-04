# SPDX-License-Identifier: Apache-2.0
"""How to call the operators that have no section of their own in ``jax_flydsl/ops/README.md``.

Three short functions: a SwiGLU MLP block (SwiGLU plus the dense GEMM), the dense GEMM's three
layouts, and the MXFP8 quantizers. The README blocks are literal slices of this file, and
``tests/kernels/test_operator_examples.py`` runs every function against a float32 reference.
"""

from jax_flydsl.ops import (
    dequantize_mxfp8,
    gemm_bf16,
    gemm_bf16_nn,
    gemm_bf16_tn,
    quantize_mxfp8_grouped,
    quantize_mxfp8_weights,
    swiglu,
)


def mlp(x, w_gate_up, w_down, probs=None):
    """x [M, D], w_gate_up [2*I, D], w_down [D, I] -> [M, D]. Weights are stored [out, in]."""
    h = gemm_bf16(x, w_gate_up)  # [M, 2I]: x @ w_gate_up.T
    act = swiglu(h, probs)  # [M, I]: silu(gate) * up, times probs[m] if given
    return gemm_bf16(act, w_down)  # [M, D]


def dense_layouts(a, w, b, a_t):
    """The same GEMM in the three layouts. a [M, K], w [N, K], b [K, N], a_t [K, M]."""
    c_nt = gemm_bf16(a, w)  # a @ w.T: the layout of a linear layer's weight
    c_nn = gemm_bf16_nn(a, b)  # a @ b
    c_tn = gemm_bf16_tn(a_t, b)  # a_t.T @ b
    return c_nt, c_nn, c_tn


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
