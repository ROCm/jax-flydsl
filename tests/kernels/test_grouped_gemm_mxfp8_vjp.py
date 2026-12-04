# SPDX-License-Identifier: Apache-2.0
"""The differentiable grouped MXFP8 GEMM: all three GEMMs of a training step.

Checked two ways, because neither alone is enough. The tight checks dequantize
the operands the op itself quantized and redo the matmul in float32, which takes
quantization out of the comparison and leaves only whether each GEMM contracted
the right elements -- the transposes, the two padding regimes, and the tight
write are what those catch. The loose checks compare against the unquantized
bf16 math instead, which is the only thing that can tell you the op computes the
right *function* rather than a self-consistent wrong one; a swapped orientation
that both sides shared would survive the tight checks and not these.
"""

import pytest

pytest.importorskip("flydsl", reason="requires the FlyDSL compiler wheel")

# Integration test: builds a FlyDSL kernel (imports flydsl at build time).
pytestmark = pytest.mark.integration

import jax
import jax.numpy as jnp
import numpy as np
from tests._numerics import frob_rel_err

from jax_flydsl.ops.grouped_gemm_mxfp8 import grouped_gemm_mxfp8, grouped_gemm_mxfp8_gate_up
from jax_flydsl.ops.quantize_mxfp8 import (
    dequantize_mxfp8,
    quantize_mxfp8_grouped,
    quantize_mxfp8_weights,
)

# Same budget as the raw GEMM tests: with both sides seeing identical fp8 values
# and power-of-two scales, all that is left is one rounding on the way out.
TOL = 5e-3

# Against unquantized bf16. E4M3 operands with a scale per 32 lose about a
# percent, and the E5M2 gradient rather more; a wrong contraction is off by
# order one, so anything in between is unambiguous.
FUZZY_TOL = 0.15

# Both are contracted somewhere in the step, so both are constrained, and they
# differ so that a transposed operand cannot pass on shape alone.
K = 256
N = 384

# Ragged, and neither a multiple of the 64-row nor the 128-row padding, so the
# two padded layouts genuinely disagree about where group 1 starts.
SIZES = [200, 300]


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def _operands(rng):
    offs = jnp.asarray(np.concatenate([[0], np.cumsum(SIZES)]).astype(np.int32))
    total_m = int(offs[-1])
    a = jnp.asarray(rng.standard_normal((total_m, K)) * 0.5, jnp.bfloat16)
    b = jnp.asarray(rng.standard_normal((len(SIZES), K, N)) * 0.5, jnp.bfloat16)
    dout = jnp.asarray(rng.standard_normal((total_m, N)) * 0.5, jnp.bfloat16)
    return a, b, offs, dout


def _grads(a, b, offs, dout):
    _, vjp = jax.vjp(lambda x, w: grouped_gemm_mxfp8(x, w, offs), a, b)
    return vjp(dout)


# --------------------------------------------------------------------------- #
# Against the op's own operands, dequantized
# --------------------------------------------------------------------------- #


def _dequantized_references(a, b, offs, dout):
    """Redo all three GEMMs in float32 on exactly the values the kernels saw."""
    g, k, n = b.shape
    sizes = np.diff(np.asarray(offs))

    qa = quantize_mxfp8_grouped(a, offs)
    qd = quantize_mxfp8_grouped(dout, offs, out_dtype=jnp.float8_e5m2)
    b_row, b_row_scale, b_col, b_col_scale = quantize_mxfp8_weights(b, jnp.float8_e4m3fn)

    a_row = dequantize_mxfp8(qa["row"], qa["row_scale"])
    a_col = dequantize_mxfp8(qa["col"], qa["col_scale"])
    d_row = dequantize_mxfp8(qd["row"], qd["row_scale"])
    d_col = dequantize_mxfp8(qd["col"], qd["col_scale"])
    w_row = dequantize_mxfp8(b_row.reshape(g * n, k), b_row_scale).reshape(g, n, k)
    w_col = dequantize_mxfp8(b_col.reshape(g * k, n), b_col_scale).reshape(g, k, n)

    ro = np.asarray(qa["row_offsets"])
    do = np.asarray(qd["row_offsets"])
    co = np.asarray(qd["col_offsets"])

    # Every group reads from its own padded start and lands tight, which is what
    # lets the result come back dense without a gather.
    out = jnp.concatenate(
        [a_row[ro[i] : ro[i] + sizes[i]] @ w_row[i].T for i in range(g)]
    )
    grad_a = jnp.concatenate(
        [d_row[do[i] : do[i] + sizes[i]] @ w_col[i].T for i in range(g)]
    )
    grad_b = jnp.stack(
        [
            a_col[:, co[i] : co[i] + sizes[i]] @ d_col[:, co[i] : co[i] + sizes[i]].T
            for i in range(g)
        ]
    )
    return out, grad_a, grad_b


def test_forward_matches_dequantized_matmul(rng):
    a, b, offs, dout = _operands(rng)
    out = grouped_gemm_mxfp8(a, b, offs)
    ref_out, _, _ = _dequantized_references(a, b, offs, dout)

    assert out.shape == (sum(SIZES), N)
    assert out.dtype == jnp.bfloat16
    assert frob_rel_err(out, ref_out) < TOL


def test_gradients_match_dequantized_matmuls(rng):
    a, b, offs, dout = _operands(rng)
    grad_a, grad_b = _grads(a, b, offs, dout)
    _, ref_a, ref_b = _dequantized_references(a, b, offs, dout)

    assert grad_a.shape == a.shape
    assert grad_b.shape == b.shape
    assert frob_rel_err(grad_a, ref_a) < TOL
    assert frob_rel_err(grad_b, ref_b) < TOL


# --------------------------------------------------------------------------- #
# Against unquantized bf16
# --------------------------------------------------------------------------- #


def _bf16_references(a, b, offs, dout):
    g = b.shape[0]
    offs = np.asarray(offs)
    a32, b32, d32 = (x.astype(jnp.float32) for x in (a, b, dout))
    rows = [slice(int(offs[i]), int(offs[i + 1])) for i in range(g)]
    return (
        jnp.concatenate([a32[r] @ b32[i] for i, r in enumerate(rows)]),
        jnp.concatenate([d32[r] @ b32[i].T for i, r in enumerate(rows)]),
        jnp.stack([a32[r].T @ d32[r] for i, r in enumerate(rows)]),
    )


def test_forward_approximates_unquantized(rng):
    a, b, offs, dout = _operands(rng)
    ref_out, _, _ = _bf16_references(a, b, offs, dout)
    assert frob_rel_err(grouped_gemm_mxfp8(a, b, offs), ref_out) < FUZZY_TOL


def test_gradients_approximate_unquantized(rng):
    a, b, offs, dout = _operands(rng)
    grad_a, grad_b = _grads(a, b, offs, dout)
    _, ref_a, ref_b = _bf16_references(a, b, offs, dout)
    assert frob_rel_err(grad_a, ref_a) < FUZZY_TOL
    assert frob_rel_err(grad_b, ref_b) < FUZZY_TOL


def test_each_group_gradient_is_independent(rng):
    """A group's cotangent must reach its own expert and no other.

    The offsets are the one thing that ties the three GEMMs together, and they
    are threaded through two different padded layouts to get here. If either is
    off by a group, zeroing one group's cotangent leaks into a neighbour.
    """
    a, b, offs, dout = _operands(rng)
    masked = jnp.where(
        (jnp.arange(dout.shape[0]) < SIZES[0])[:, None], dout.astype(jnp.float32), 0.0
    ).astype(jnp.bfloat16)

    grad_a, grad_b = _grads(a, b, offs, masked)

    assert np.abs(np.asarray(grad_a[SIZES[0] :], np.float32)).max() == 0.0
    assert np.abs(np.asarray(grad_b[1], np.float32)).max() == 0.0
    assert np.abs(np.asarray(grad_a[: SIZES[0]], np.float32)).max() > 0.0
    assert np.abs(np.asarray(grad_b[0], np.float32)).max() > 0.0


# --------------------------------------------------------------------------- #
# Plumbing
# --------------------------------------------------------------------------- #


def test_jit(rng):
    a, b, offs, dout = _operands(rng)
    eager = grouped_gemm_mxfp8(a, b, offs)
    assert frob_rel_err(jax.jit(grouped_gemm_mxfp8)(a, b, offs), eager) == 0.0

    jitted = jax.jit(lambda x, w, d: jax.vjp(lambda p, q: grouped_gemm_mxfp8(p, q, offs), x, w)[1](d))
    ga, gb = jitted(a, b, dout)
    ref_a, ref_b = _grads(a, b, offs, dout)
    assert frob_rel_err(ga, ref_a) == 0.0
    assert frob_rel_err(gb, ref_b) == 0.0


def test_grad_through_a_scalar_loss(rng):
    """The path a real training step actually takes."""
    a, b, offs, _ = _operands(rng)
    loss = lambda x, w: jnp.sum(grouped_gemm_mxfp8(x, w, offs).astype(jnp.float32) ** 2)
    ga, gb = jax.grad(loss, argnums=(0, 1))(a, b)
    assert ga.shape == a.shape and gb.shape == b.shape
    assert np.isfinite(np.asarray(ga, np.float32)).all()
    assert np.isfinite(np.asarray(gb, np.float32)).all()


def test_rejects_unsupported_inputs(rng):
    a, b, offs, _ = _operands(rng)

    with pytest.raises(ValueError, match="a must be 2D"):
        grouped_gemm_mxfp8(a.reshape(-1), b, offs)
    with pytest.raises(ValueError, match="b must be 3D"):
        grouped_gemm_mxfp8(a, b[0], offs)
    with pytest.raises(ValueError, match="must both be bf16 or both fp16"):
        grouped_gemm_mxfp8(a.astype(jnp.float32), b.astype(jnp.float32), offs)
    with pytest.raises(ValueError, match="share K"):
        grouped_gemm_mxfp8(a[:, :128], b, offs)
    with pytest.raises(ValueError, match="group_offsets must be"):
        grouped_gemm_mxfp8(a, b, offs[:-1])


def test_gate_up_matches_two_separate_gemms(rng):
    """One shared quant of the activation must match two independent calls."""
    a, w0, offs, d0 = _operands(rng)
    _, w1, _, d1 = _operands(np.random.default_rng(1))

    def separate(x, u, v):
        return grouped_gemm_mxfp8(x, u, offs), grouped_gemm_mxfp8(x, v, offs)

    def shared(x, u, v):
        return grouped_gemm_mxfp8_gate_up(x, u, v, offs)

    out_sep, vjp_sep = jax.vjp(separate, a, w0, w1)
    out_one, vjp_one = jax.vjp(shared, a, w0, w1)
    assert frob_rel_err(out_one[0], out_sep[0]) < TOL
    assert frob_rel_err(out_one[1], out_sep[1]) < TOL

    g_sep = vjp_sep((d0, d1))
    g_one = vjp_one((d0, d1))
    for got, ref in zip(g_one, g_sep):
        assert frob_rel_err(got, ref) < TOL


def test_rejects_n_that_only_the_backward_would_reject(rng):
    """N is a free dim going forward, so nothing forward-only would catch this.

    It is the data gradient's contraction, and that is the tile-aligned one, so
    the constraint has to be stated by the differentiable op rather than
    discovered on the backward pass.
    """
    _, _, offs, _ = _operands(rng)
    a = jnp.zeros((sum(SIZES), K), jnp.bfloat16)
    b = jnp.zeros((len(SIZES), K, 320), jnp.bfloat16)
    with pytest.raises(ValueError, match="N=320 must be a multiple of 128"):
        grouped_gemm_mxfp8(a, b, offs)
