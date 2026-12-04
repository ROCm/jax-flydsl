# SPDX-License-Identifier: Apache-2.0
"""Dense bf16 GEMM from JAX, in the three layouts a training step needs.

``C = A @ B.T`` (NT) is the forward. Its two gradients contract over different
axes, so they need different layouts:

    forward   C = A @ B.T    NT    A[M,K], B[N,K] -> C[M,N]
    dgrad     Ab = Cb @ B    NN    Cb[M,N], B[N,K] -> Ab[M,K]
    wgrad     Bb = Cb.T @ A  TN    Cb[M,N], A[M,K] -> Bb[N,K]

Every operand goes in exactly as it is already stored; the kernels absorb the
transposes into their addressing, so no tensor is ever materialised transposed.

``gemm_bf16`` composes the three into a differentiable op. Note that each layout
constrains whichever axis it contracts over, so a differentiable call constrains
all three: the forward contracts over K, dgrad over N, and wgrad over M, leaving
M, N and K each required to be a multiple of 64 and at least 128. A
forward-only ``gemm_bf16_nt`` call only constrains K.
"""

import jax
import jax.numpy as jnp

from jax_flydsl import flydsl_call
from jax_flydsl.device_utils import require_gfx950

# K depth per LDS tile, from the kernel's BLOCK_K. K must be a whole number of
# these, and the pipeline needs at least two iterations to software-pipeline.
K_MULTIPLE = 64
MIN_K = 2 * K_MULTIPLE

BLOCK_M = 256
BLOCK_N = 256
# Tile-scheduling group width. Measured best or tied-best of {1, 4, 8} at both
# 4096^3 and 8192x8192x1024, and worth ~8% over GROUP_M=1 at the short-K shape.
# Matches the tuned default in Primus-Turbo's own benchmark.
GROUP_M = 4
NUM_XCD = 8


def _check(name: str, a: jax.Array, b: jax.Array, k_axis_a: int, k_axis_b: int) -> None:
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"{name}: both operands must be 2D, got {a.shape} and {b.shape}")
    if a.dtype != jnp.bfloat16 or b.dtype != jnp.bfloat16:
        raise ValueError(f"{name}: only bfloat16 supported, got {a.dtype} and {b.dtype}")
    ka, kb = a.shape[k_axis_a], b.shape[k_axis_b]
    if ka != kb:
        raise ValueError(f"{name}: contraction mismatch, {ka} vs {kb} (shapes {a.shape}, {b.shape})")
    if ka % K_MULTIPLE != 0:
        raise ValueError(f"{name}: K={ka} must be a multiple of {K_MULTIPLE}")
    if ka < MIN_K:
        raise ValueError(f"{name}: K={ka} must be at least {MIN_K}")


def _call(launcher, x: jax.Array, y: jax.Array, m: int, n: int) -> jax.Array:
    """Run a dense launcher. Buffers are flat 1D; the kernel indexes them itself."""
    out = flydsl_call(
        x.reshape(-1),
        y.reshape(-1),
        kernel=launcher,
        out_shape=jax.ShapeDtypeStruct((m * n,), jnp.bfloat16),
        scalars={"c_m": m, "c_n": n},
        output_positions=[2],
    )
    return out.reshape(m, n)


def gemm_bf16_nt(a: jax.Array, b: jax.Array) -> jax.Array:
    """``C = A @ B.T`` with ``A[M,K]``, ``B[N,K]`` -> ``C[M,N]``."""
    from jax_flydsl.kernels.gemm_bf16 import _compile_dense_nt
    require_gfx950("gemm_bf16_nt")

    _check("gemm_bf16_nt", a, b, k_axis_a=1, k_axis_b=1)
    m, k = a.shape
    n = b.shape[0]
    launcher = _compile_dense_nt(
        K=k, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, GROUP_M=GROUP_M, num_xcd=NUM_XCD
    )
    return _call(launcher, a, b, m, n)


def gemm_bf16_nn(a: jax.Array, b: jax.Array) -> jax.Array:
    """``C = A @ B`` with ``A[M,K]``, ``B[K,N]`` -> ``C[M,N]``."""
    from jax_flydsl.kernels.gemm_bf16 import _compile_dense_nn_tn
    require_gfx950("gemm_bf16_nn")

    _check("gemm_bf16_nn", a, b, k_axis_a=1, k_axis_b=0)
    m, k = a.shape
    n = b.shape[1]
    launcher = _compile_dense_nn_tn(
        K=k, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, GROUP_M=GROUP_M, num_xcd=NUM_XCD,
        a_transpose=False, n_tail=n % BLOCK_N,
    )
    return _call(launcher, a, b, m, n)


def gemm_bf16_tn(a: jax.Array, b: jax.Array) -> jax.Array:
    """``C = A.T @ B`` with ``A[K,M]``, ``B[K,N]`` -> ``C[M,N]``."""
    from jax_flydsl.kernels.gemm_bf16 import _compile_dense_nn_tn
    require_gfx950("gemm_bf16_tn")

    _check("gemm_bf16_tn", a, b, k_axis_a=0, k_axis_b=0)
    k, m = a.shape
    n = b.shape[1]
    launcher = _compile_dense_nn_tn(
        K=k, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, GROUP_M=GROUP_M, num_xcd=NUM_XCD,
        a_transpose=True, n_tail=n % BLOCK_N,
    )
    return _call(launcher, a, b, m, n)


@jax.custom_vjp
def gemm_bf16(a: jax.Array, b: jax.Array) -> jax.Array:
    """Differentiable ``C = A @ B.T``, with ``A[M,K]``, ``B[N,K]``.

    Both gradients are computed by FlyDSL kernels in their native layout, so
    neither operand is transposed in memory.
    """
    return gemm_bf16_nt(a, b)


def _gemm_bf16_fwd(a, b):
    return gemm_bf16_nt(a, b), (a, b)


def _gemm_bf16_bwd(res, cbar):
    a, b = res
    return gemm_bf16_nn(cbar, b), gemm_bf16_tn(cbar, a)


gemm_bf16.defvjp(_gemm_bf16_fwd, _gemm_bf16_bwd)
