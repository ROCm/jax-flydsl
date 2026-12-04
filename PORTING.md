# Porting a kernel to JAX

How to get any FlyDSL kernel callable from JAX code, whether you are writing a new one or
bringing over one that already runs under PyTorch. The worked
example is [`examples/scale_add.py`](examples/scale_add.py), tested in
[`tests/bridge/test_example_scale_add.py`](tests/bridge/test_example_scale_add.py).

A port is three files and one rule: **the kernel never imports JAX, and the op never touches
MLIR.**

| Layer | Lives in | Contains |
|---|---|---|
| Kernel | `jax_flydsl/kernels/<op>.py` | FlyDSL code and a builder that returns a `@flyc.jit` launcher |
| Op | `jax_flydsl/ops/<op>.py` | Shape and dtype checks, the `flydsl_call`, the `custom_vjp` |
| Test | `tests/kernels/test_<op>.py` | Reference comparison, gradients, `jit` and `scan` |

Name it `<op>_<dtype>[_<variant>]` (`grouped_gemm_bf16_wgrad`), the same in both trees, and
export it from `jax_flydsl/ops/__init__.py`. Examples that are not shipped ops live in
`examples/` instead.

## 1. What `flydsl_call` needs

```python
y = flydsl_call(a, b, kernel=launcher, out_shape=jax.ShapeDtypeStruct((n,), jnp.bfloat16),
                scalars={"alpha": 0.5})
```

| You provide | Rule |
|---|---|
| `kernel` | A `@flyc.jit` launcher. Each parameter must be annotated: `fx.Tensor` or `fx.Pointer` is a buffer, `fx.Int32` / `Int64` / `Float32` / `Float64` is a scalar, `fx.Stream` is injected for you and is never passed |
| `*arrays` | The launcher's input buffers, positionally, **in launcher order with the outputs skipped** |
| `out_shape` | A `ShapeDtypeStruct`, or a list or pytree of them. These are the output buffers |
| `output_positions` | Which launcher buffer slots are outputs. Default: the last `len(out_shape)`. `[0]`, `[1, 3]`, `[2, 5, 6]` are all fine |
| `scalars` | `{launcher_param_name: value}`, covering every scalar parameter |
| `input_output_aliases` | `{input_index: output_index}` for in-place kernels; the aliased buffer counts once |

Things that follow from how it works:

- **Scalars are Python numbers known at trace time.** They travel in the call's payload, so
  changing the value does not recompile. A traced value (a `jit` argument, or an argument of a
  `custom_vjp` function) fails with a JAX tracer error: close over it, or mark it static. To
  vary something per step on the device, pass a one-element array as a buffer and let the
  kernel read it.
- **A kernel is compiled once per distinct launcher**, so per shape, dtype and any value your
  builder closes over. Build launchers in a function and wrap it in `functools.lru_cache`, as
  every op here does.
- **At most 128 arguments per call** (buffers plus scalars).
- **It works eagerly and under `jit`.** Wrap it in `jit` for production so it composes with the
  surrounding JAX code and the trace is cached.
- **Arrays keep their shape.** The launcher is built with each array's shape and dtype. A kernel
  that indexes flat memory, like the ones here, works just as well on `x.reshape(-1)`.
- **Outputs start uninitialized.** A kernel must write every output element, or the op must
  zero what it skips (section 3).
- The bridge raises `ValueError` before launching for the wrong number of buffers (`fx.Tensor
  parameters`), a missing scalar (`missing scalars`), or an unknown one (`unknown scalar
  names`), and `TypeError` if `kernel` is not a `@flyc.jit` function.

## 2. Worked example - How to write a kernel and hook it up

`y = a + alpha * b` over bf16 arrays of any rank, with a gradient. It is small, but it has the
parts a real port has: bf16 vectors, a runtime scalar, a custom VJP.

**The kernel and its launcher**, JAX-free. `n` and the block sizes are Python values baked into
the launcher; `alpha` is a runtime scalar:

```python
@functools.lru_cache(maxsize=None)  # one launcher per length, not one per call
def build_scale_add_module(n: int):
    """Launcher for ``y = a + alpha * b`` over flat bf16 buffers of ``n`` elements."""
    assert n % PER_BLOCK == 0

    @flyc.kernel
    def kernel(A: fx.Tensor, B: fx.Tensor, Y: fx.Tensor, alpha: fx.Float32):
        f32v = fx.T.vec(VEC, fx.T.f32)
        bf16v = fx.T.vec(VEC, fx.T.bf16)
        off = (fx.block_idx.x * fx.Int32(BLOCK) + fx.thread_idx.x) * fx.Int32(VEC)
        ra, rb, ry = (create_buffer_resource(t, max_size=True) for t in (A, B, Y))
        a = fx.arith.extf(f32v, buffer_load(ra, off, vec_width=VEC, dtype=fx.T.bf16))
        b = fx.arith.extf(f32v, buffer_load(rb, off, vec_width=VEC, dtype=fx.T.bf16))
        y = fx.arith.addf(a, fx.arith.mulf(b, vector.broadcast(f32v, fx.as_ir_value(alpha))))
        buffer_store(fx.arith.trunc_f(bf16v, y), ry, off)

    @flyc.jit
    def launcher(A: fx.Tensor, B: fx.Tensor, Y: fx.Tensor, alpha: fx.Float32):
        kernel(A, B, Y, alpha).launch(grid=(n // PER_BLOCK, 1, 1), block=(BLOCK, 1, 1))

    return launcher
```

The pattern for 16-bit data is load a vector, `extf` to f32, compute, `trunc_f` back, store.
`fx.as_ir_value` turns an `fx.Float32` parameter into the value vector ops accept.

**The op**: checks, then the call. The kernel runs without bounds checks (`max_size=True`
buffer descriptors), so a ragged tail would read and write past the end; the op refuses it:

```python
def _scale_add(a: jax.Array, b: jax.Array, alpha: float) -> jax.Array:
    if a.shape != b.shape:
        raise ValueError(f"scale_add: shape mismatch {a.shape} vs {b.shape}")
    if a.dtype != jnp.bfloat16 or b.dtype != jnp.bfloat16:
        raise ValueError(f"scale_add: only bfloat16 supported, got {a.dtype} and {b.dtype}")
    # The kernel runs without bounds checks, so a ragged tail would read and write past the end.
    if a.size % PER_BLOCK:
        raise ValueError(f"scale_add: size {a.size} must be a multiple of {PER_BLOCK}")
    y = flydsl_call(
        a.reshape(-1),  # the kernel indexes flat memory, so any rank works
        b.reshape(-1),
        kernel=build_scale_add_module(a.size),
        out_shape=jax.ShapeDtypeStruct((a.size,), jnp.bfloat16),
        scalars={"alpha": alpha},  # a Python number known at trace time
    )
    return y.reshape(a.shape)
```

**The gradient.** `flydsl_call` has no derivative of its own (`jax.grad` through it raises), so
wrap the op in `jax.custom_vjp`. Mark the scalar `nondiff_argnums` or `custom_vjp` turns it into a
tracer. Here the backward reuses the forward kernel:

```python
# alpha is nondiff so custom_vjp leaves it a Python number; the bridge needs it concrete.
@partial(jax.custom_vjp, nondiff_argnums=(2,))
def scale_add(a: jax.Array, b: jax.Array, alpha: float) -> jax.Array:
    """``a + alpha * b``. Differentiable in ``a`` and ``b``; ``alpha`` is a constant."""
    return _scale_add(a, b, alpha)


def _fwd(a, b, alpha):
    return _scale_add(a, b, alpha), None  # nothing to save: the gradients need only g and alpha


def _bwd(alpha, _, g):
    # d/da is the cotangent itself; d/db is alpha * g, the forward kernel again with a = 0.
    return g, _scale_add(jnp.zeros_like(g), g, alpha)


scale_add.defvjp(_fwd, _bwd)
```

A backward that needs the inputs returns them from `_fwd` as the residual, as
[`examples/relu.py`](examples/relu.py) does, and a separate backward kernel is just another
launcher and another `flydsl_call`.

**Using it:**

```python
y = scale_add(a, b, 0.5)                                    # eager
y = jax.jit(lambda a, b: scale_add(a, b, 0.5))(a, b)        # alpha closed over
da, db = jax.grad(lambda a, b: scale_add(a, b, 0.5).sum(), argnums=(0, 1))(a, b)
```

## 3. Where a kernel and JAX disagree

| Your kernel needs | Do this | Seen in |
|---|---|---|
| A temporary buffer | JAX cannot hand a kernel scratch space. Declare it as an extra **output** and drop it | `ops/grouped_gemm_mxfp8.py`: `c, _a_sp, _b_sp = flydsl_call(...)` |
| A buffer it won't touch this call | Pass a one-element dummy; every launcher parameter needs an argument | `ops/swiglu.py`: `_unused()` |
| `int64` index tables | JAX runs with x64 off, so `int64` silently becomes `int32`. Pass an `int32` array of `[value, 0]` pairs, which is the same bytes | `ops/_ragged.py`: `as_i64_bytes` |
| `fp8` operands | The adapter passes them as raw bytes (a `uint8` view). The MXFP8 ops bitcast to `int8` first because their kernels declare `int8` buffers, so match what your kernel declares. There is no FP4 dtype yet: pass packed 4-bit data as `uint8` | `ops/grouped_gemm_mxfp8.py`: `_as_i8` |
| Sizes that change every step (token counts per expert) | Keep array shapes static, pad to the worst case, and pass the counts as a device array the kernel reads. No host sync | `ops/grouped_gemm_bf16.py`, `ops/swiglu.py` |
| Output rows it never writes | Those rows hold whatever the allocator left. Zero them in the op (`jnp.where`) | the grouped GEMMs: `_ragged.zero_outside` |
| An output it accumulates into (atomics, `+=`) | Pass `jnp.zeros(...)` as an input and alias it onto that output with `input_output_aliases={input: output}` | the RMSNorm port in section 4 |
| Host-side preparation (tile tables, offsets) | Do it in `jnp` so it runs on the device inside `jit` | `ops/grouped_gemm_bf16.py`: `_m_tile_table` |
| The output at a slot other than the last | `output_positions=[...]` | `ops/swiglu.py` (`[1]`), the MXFP8 GEMM (`[2, 5, 6]`) |

## 4. Porting a kernel that already runs under PyTorch

This is how the grouped GEMMs, the MXFP8 quantizer and SwiGLU came over from Primus-Turbo. The
device code stays as it is; the host code around it is replaced.

1. **Copy the device code unchanged.** Put it in `kernels/<op>.py` and add a header naming where
   it came from (repository, path, commit) and listing every local change, as the kernel files
   here do. Keep the license header.
2. **Delete the torch wrapper**: output allocation, `torch.cuda.current_stream()`,
   `flyc.from_torch_tensor`, its compile-cache dict, and any `import torch`. `flydsl_call` owns
   allocation, the stream and the compile cache.
3. **Annotate every launcher buffer parameter `fx.Tensor`.** Upstream launchers often leave them
   bare; the bridge cannot classify those and raises `Cannot classify launcher param 'A' with
   annotation <class 'inspect._empty'>`.
4. **Move host preparation to `jnp`** (section 3), so it runs on the device under `jit`.
5. **Turn `torch.empty` outputs into `out_shape`**, and scratch into extra outputs.
6. **Check argument order.** `flydsl_call` takes inputs positionally and outputs separately; the
   launcher signature is the contract, so read it, not the old wrapper.
7. **Test it** (section 6), including a shape the original never saw.

For example, ROCm/FlyDSL's RMSNorm (`kernels/norm/` at commit `2921a31a`) comes over with its
forward and backward kernels unmodified. Its launchers already annotate every parameter and take
a `stream` default, so the whole port is the JAX side:

```python
fwd_kernel = functools.lru_cache(maxsize=None)(lambda n: build_rmsnorm_module(n, "bf16", store_rstd=True))
bwd_kernel = functools.lru_cache(maxsize=None)(lambda n: build_rmsnorm_bwd_module(n, "bf16"))

def _fwd_call(x, gamma):  # launcher(Input, Gamma, Output, Rstd, m_in)
    m, n = x.shape
    return flydsl_call(x, gamma, kernel=fwd_kernel(n), scalars={"m_in": m},
                       out_shape=[jax.ShapeDtypeStruct((m, n), x.dtype), jax.ShapeDtypeStruct((m,), jnp.float32)])

@jax.custom_vjp
def rmsnorm(x, gamma):
    return _fwd_call(x, gamma)[0]

def _fwd(x, gamma):
    y, rstd = _fwd_call(x, gamma)
    return y, (x, gamma, rstd)

def _bwd(res, dy):  # launcher(Input, Gamma, DY, Rstd, DX, DWeight, m_in)
    x, gamma, rstd = res
    m, n = x.shape
    # DWeight is accumulated with atomics, so it must start at zero: pass zeros in and alias them out.
    dx, dw = flydsl_call(x, gamma, dy, rstd, jnp.zeros((n,), jnp.float32), kernel=bwd_kernel(n),
                         scalars={"m_in": m}, input_output_aliases={4: 1},
                         out_shape=[jax.ShapeDtypeStruct((m, n), x.dtype), jax.ShapeDtypeStruct((n,), jnp.float32)])
    return dx, dw.astype(gamma.dtype)

rmsnorm.defvjp(_fwd, _bwd)
```

It matches a plain-JAX RMSNorm to bf16 rounding, gradients included, under `jit`, `vmap` and `scan`.

## 5. What works around your op

Checked on MI355X with the ops in this repo:

| | |
|---|---|
| `jax.jit` | works |
| `jax.grad` | works through a `custom_vjp`; there is no gradient without one |
| `lax.scan`, `jax.checkpoint` | work; `scale_add` under `scan` equals the plain loop exactly |
| `shard_map` across GPUs | works; the result matches a single device exactly |
| `jax.vmap` | works as a loop: one launch per batch element. For speed, fold the batch into the kernel |

## 6. Test checklist

A port should have:

- the wrong dtype, shape and size each raise `ValueError` (the bridge will not catch a bad size);
- the output against a plain JAX or NumPy reference, at the awkward shapes first: ragged,
  empty, one block, off-tile;
- both gradients against `jax.vjp` of the reference, with a **non-uniform cotangent** so a
  dropped or mis-scaled one fails;
- `jit`, and `lax.scan` over a few layers;
- if you claim speed, a benchmark against what XLA does without your kernel
  ([`benchmarks/`](benchmarks/README.md)).

[`tests/bridge/test_example_scale_add.py`](tests/bridge/test_example_scale_add.py) is the small
template; [`tests/kernels/test_swiglu.py`](tests/kernels/test_swiglu.py) is a full one.

## 7. When it does not work

```bash
JAX_TRACEBACK_FILTERING=off python3 my_script.py       # the unfiltered JAX trace
FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR=/tmp/ir python3 my_script.py   # the MLIR at each stage
```

Inside a `@flyc.kernel` body, FlyDSL rewrites Python control flow into device control flow. Use
`const_expr(...)` for a branch that should resolve at compile time, and put helpers that must
not be rewritten at module level (the grouped kernels do both).

## 8. Writing the kernel itself

This repo bridges kernels; it does not teach the DSL. Start from the
[FlyDSL docs](https://github.com/ROCm/FlyDSL), and read the closest kernel here:

| To learn | Read |
|---|---|
| The minimum: one launch, a buffer in and out | [`examples/vec_add.py`](examples/vec_add.py) |
| A forward and a backward kernel | [`examples/relu.py`](examples/relu.py) |
| bf16 vectors and a runtime scalar | [`examples/scale_add.py`](examples/scale_add.py) |
| Row-wise work with a reduction, tuned | `jax_flydsl/kernels/swiglu.py` |
| Matrix-core (MFMA) tiles | `jax_flydsl/kernels/gemm_bf16.py` |
| Ragged groups, per-tile tables, XCD swizzle | `jax_flydsl/kernels/grouped_gemm/grouped_gemm_bf16.py` |
| Block-scaled quantization | `jax_flydsl/kernels/quantize/quantize_mxfp8.py` |
