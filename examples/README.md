# examples

Minimal FlyDSL kernels wrapped with `flydsl_call`, each with a `custom_vjp`.

They exist to show the smallest complete pattern for putting a kernel on the
bridge, and they double as the fixtures the bridge tests run against. Production
kernels live in [`jax_flydsl/kernels/`](../jax_flydsl/kernels/README.md) and are
reached through `jax_flydsl.ops`.

| Module | Kernel |
| ------ | ------ |
| `vec_add.py` | `c = a + b` |
| `mul.py` | `c = a * b` |
| `relu.py` | `max(x, 0)`, with a separate backward kernel |
| `operator_usage.py` | How to call SwiGLU, the dense GEMM's three layouts and the MXFP8 quantizers; the usage examples in [`jax_flydsl/ops/README.md`](../jax_flydsl/ops/README.md), run by the tests |
| `scale_add.py` | `a + alpha * b` over bf16 arrays: vector loads, a runtime scalar, a custom VJP. The worked example in [`PORTING.md`](../PORTING.md) |

Each file has two halves: a `build_*_module` function that emits the FlyDSL
kernel, and a thin JAX wrapper that calls it through `flydsl_call`. `relu.py`
additionally builds a backward kernel, so it shows what a non-trivial gradient
looks like.

## Using them

These are importable modules, not scripts — there is no `__main__`. `examples/` is not installed with
the package, so run Python from the repository root:

```python
import jax, jax.numpy as jnp
from examples.vec_add import vec_add

a = jnp.arange(256, dtype=jnp.float32)
print(jax.jit(vec_add)(a, a))
```

Constraints, kept deliberately tight so the kernels stay readable: `vec_add`, `mul` and
`relu` take float32, 1-D arrays whose length is a multiple of `BLOCK` (256); `scale_add` takes
bfloat16 arrays of any rank whose size is a multiple of 2048.

Requires the FlyDSL compiler wheel (`setup_env.sh`) and a GPU.

## Their other job

Most of `tests/bridge/` runs against these kernels — `vec_add` alone covers
eager and jit parity, custom VJP, shape-driven cache growth, sharding, and
multi-device dispatch. That is why they are simple: a bridge bug should be
obvious in the result, not buried in kernel arithmetic.

They are dev/test-only. `examples/` is not in the wheel's package list; pytest
picks it up via `pythonpath` in `pyproject.toml`.
