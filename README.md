# jax-flydsl

> Call any [FlyDSL](https://github.com/ROCm/FlyDSL) GPU kernel from JAX on AMD GPUs, plus a set of ready-made custom ops (grouped GEMM, attention and more).

[FlyDSL](https://github.com/ROCm/FlyDSL) is a Python DSL for writing fast AMD GPU kernels. jax-flydsl is a bridge that can - 

1. **It lets you use any FlyDSL kernel from JAX.** Wrap a kernel with `flydsl_call` and it behaves like a normal JAX function: it works under `jit`, `grad`, `lax.scan` and `shard_map`, with no changes to FlyDSL. To bring your own kernel, follow the [porting guide](PORTING.md).
2. **It also ships ready-made custom ops**, built on that bridge: grouped GEMM (bf16 and MXFP8), SwiGLU, dense GEMM, MXFP8 quantizers and causal flash attention. Import them and call them like any JAX function; see the [operator reference](jax_flydsl/ops/README.md#operators).

## What's in it

| | |
|---|---|
| **The bridge** | `flydsl_call`: turns a FlyDSL `@flyc.jit` kernel into a JAX operation. Start with the [porting guide](PORTING.md). |
| **Operators** | MoE training ops: grouped GEMM, SwiGLU, dense GEMM, quantizers, attention. What each computes, its shapes and its rules: the [operator reference](jax_flydsl/ops/README.md#operators). |
| **Examples** | Small kernels wrapped with `flydsl_call`, from a vector add up to `relu` with a custom gradient: [`examples/`](examples/README.md). |

Everything needs an AMD GPU. The bridge runs on gfx942 (MI300X / MI308X) and gfx950 (MI355X); the operators need **gfx950**.

## Quick start

A grouped GEMM with a gradient, on a GPU with [JAX for ROCm installed](#install):

```python
import jax
import jax.numpy as jnp
from jax_flydsl.ops import grouped_gemm_bf16

G, K, N, per = 4, 256, 512, 256                            # 4 experts, 256 tokens each
ka, kw = jax.random.split(jax.random.key(0))
a = jax.random.normal(ka, (G * per, K), jnp.bfloat16)     # tokens, sorted by expert
w = jax.random.normal(kw, (G, K, N), jnp.bfloat16)        # one [K, N] weight per expert
offsets = jnp.arange(G + 1, dtype=jnp.int32) * per        # where each expert's rows start

y = jax.jit(grouped_gemm_bf16)(a, w, offsets)             # a[rows_g] @ w[g] for every expert
dw = jax.grad(lambda w: grouped_gemm_bf16(a, w, offsets).astype(jnp.float32).sum())(w)
print(y.shape, dw.shape)                                  # (1024, 512) (4, 256, 512)
```

- **What each operator computes**, with its shapes and rules: the [operator reference](jax_flydsl/ops/README.md#operators).
- **Dropping the grouped GEMM into existing MoE code** (same arguments as `jax.lax.ragged_dot`), and routing
  from a top-k router: [`jax_flydsl/ops/README.md`](jax_flydsl/ops/README.md#plug-in-the-grouped-gemm).
- **Putting your own FlyDSL kernel on JAX:** [`PORTING.md`](PORTING.md).

## Install

There is no PyPI release yet, so install from a checkout of this repository.

### From a checkout

In an environment that already has JAX with the ROCm plugin (see Requirements below) and a C compiler
(`cc`; on Ubuntu, `apt-get install build-essential`). The bridge compiles a small C file on first use.

```bash
git clone <repo-url> jax-flydsl && cd jax-flydsl
pip install "flydsl>=0.3.2,<0.5"
pip install torch --index-url https://download.pytorch.org/whl/cpu   # FlyDSL imports torch; skip if it is installed
pip install --no-deps -e .
python3 -c "import jax_flydsl"
```

`--no-deps` keeps pip from replacing the JAX and jaxlib you already have. To get a working environment
from nothing, use a container (below), where [`setup_env.sh`](setup_env.sh) runs these steps.


### Requirements

| | Version |
|---|---|
| **FlyDSL** | 0.3.2 – 0.4.x (tested: 0.3.2, 0.4.1, 0.4.2) |
| **JAX** | 0.10.0 or 0.11.1 |
| **jaxlib** | same as JAX |
| **jax-rocm7-plugin** | same as JAX (`0.10.0.post1` / `0.11.1`) |
| **Python** | 3.12 |
| **ROCm** | 7.14 (also tested: the ROCm 10.2 wheels, with `jax-rocm10-plugin`) |

**Supported hardware:** the bridge runs on AMD MI300X / MI308X (gfx942) and MI355X (gfx950).
Every op in `jax_flydsl.ops` needs **gfx950** (its 16x16x32 bf16 MFMA, LDS transpose reads and
scaled MFMA) and raises a `RuntimeError` on any other GPU.

### Container

Uses the official [`rocm/jax`](https://hub.docker.com/r/rocm/jax) image from Docker Hub (pinned — `latest` floats and may change ROCm/JAX versions).
Clone the repository into the directory you mount, so it appears as `/workspace/jax-flydsl`:

```bash
cd /your/working/dir && git clone <repo-url> jax-flydsl
docker run -it \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video  \
  --ipc=host --shm-size 16G \
  -v /your/working/dir:/workspace \
  rocm/jax:rocm7.14-jax0.10.0-py3.12 \
  bash
```

Alternatively the runtime-only [TheRock](https://github.com/ROCm/TheRock) base
image, which ships ROCm through `rocm-sdk` wheels and has no `/opt/rocm`. JAX is
not preinstalled there, so install it before `setup_env.sh`:

```bash
docker run -it \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video \
  --ipc=host --shm-size 16G \
  --security-opt seccomp=unconfined \
  -v /your/working/dir:/workspace \
  ghcr.io/rocm/jax-base-ubu24.therock-7.14:7.14 \
  bash

python3 -m pip install \
  "jax==0.11.1" "jaxlib==0.11.1" \
  "jax-rocm7-plugin==0.11.1" "jax-rocm7-pjrt==0.11.1"
```

That image carries a second Python whose `pip` comes first on `PATH`, so install
with `python3 -m pip` rather than bare `pip` or the wheels land in an interpreter
that has no JAX.

### Setup inside the container

```bash
bash /workspace/jax-flydsl/setup_env.sh
```

Installs a C compiler, the FlyDSL compiler **wheel** (version range from `pyproject.toml` — bundles
LLVM/MLIR, no source build), PyTorch (CPU), pytest, and this package. The FlyDSL device kernels
are **forked** into `jax_flydsl/kernels/`, so no separate FlyDSL checkout is needed.

### Environment

No per-session sourcing required. On `import jax_flydsl`, `jax_flydsl/_env.py`
autodetects `ROCM_PATH`, `LLVM_PATH`, and `XLA_FLAGS` from the installed ROCm
tree before the GPU backend initializes. Anything you already exported wins, with
two exceptions: a `ROCM_PATH` whose tree has no `llvm/bin/ld.lld` (the `rocm/jax`
image sets one) is replaced by a detected tree that has it, and `XLA_FLAGS` gains
`--xla_gpu_cuda_data_dir` if it lacks one.

The ROCm tree is the `rocm-sdk` wheels' when they are installed (JAX's ROCm plugin
is built against them), otherwise the newest `/opt/rocm-*`, then `/opt/rocm`. If
your JAX uses a different ROCm than the wheels in your environment, export
`ROCM_PATH` to a tree that has `llvm/bin/ld.lld`. GPU arch is autodetected by
FlyDSL at compile time; override it with `FLYDSL_GPU_ARCH` if needed.

## Using the bridge directly

`flydsl_call` takes any FlyDSL `@flyc.jit` launcher and runs it from JAX. It reads the launcher's parameter
annotations to tell buffers from scalars, so there is no per-kernel glue. The smallest complete kernel:

```python
import jax
import jax.numpy as jnp
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr.typing import T
from jax_flydsl.kernels import buffer_ops
from jax_flydsl import flydsl_call


def make_vec_add(N, BLOCK):
    @flyc.kernel
    def kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        tid = fx.thread_idx.x + fx.block_idx.x * fx.Int32(BLOCK)
        rsrc_a = buffer_ops.create_buffer_resource(A, max_size=True)
        rsrc_b = buffer_ops.create_buffer_resource(B, max_size=True)
        rsrc_c = buffer_ops.create_buffer_resource(C, max_size=True)
        a = buffer_ops.buffer_load(rsrc_a, tid, vec_width=1, dtype=T.f32)
        b = buffer_ops.buffer_load(rsrc_b, tid, vec_width=1, dtype=T.f32)
        buffer_ops.buffer_store(a + b, rsrc_c, tid)

    @flyc.jit
    def launcher(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        kernel(A, B, C).launch(grid=(N // BLOCK, 1, 1), block=(BLOCK, 1, 1))

    return launcher


def vec_add(a, b):
    N = a.shape[0]
    return flydsl_call(
        a, b,
        kernel=make_vec_add(N=N, BLOCK=256),
        out_shape=jax.ShapeDtypeStruct((N,), jnp.float32),
    )

a = jnp.ones(1024, jnp.float32)
b = jnp.ones(1024, jnp.float32) * 2.0
c = jax.jit(vec_add)(a, b)
```

It works eagerly and under `jax.jit`; wrap it in `jit` for production so it composes with the surrounding
JAX code and the trace is cached.

**[`PORTING.md`](PORTING.md) is the guide for the rest**: what a launcher must look like, scalars, outputs
at any position, scratch buffers, `int64` tables and `fp8`, making a kernel differentiable, what works
around it (`jit`, `grad`, `scan`, `checkpoint` and `shard_map` work; `vmap` runs as a loop), and how to
port a kernel that already runs under PyTorch.

### `from_jax` — direct `@flyc.jit` interop

For calling `@flyc.jit` functions directly (bypassing the JAX primitive):

```python
from jax_flydsl import from_jax

a_fly = from_jax(jax_array)
my_jit_function(a_fly, ...)
```

## API reference

### `flydsl_call(*args, kernel, out_shape, scalars=None, output_positions=None, input_output_aliases=None)`

Call a FlyDSL `@flyc.jit` launcher from JAX.

| Parameter | Type | Description |
|---|---|---|
| `*args` | `jax.Array` | Input GPU arrays, in the launcher's input order |
| `kernel` | `JitFunction` | A FlyDSL `@flyc.jit` launcher |
| `out_shape` | `ShapeDtypeStruct` or list | Output shape spec(s) for the kernel outputs |
| `scalars` | `dict[str, number]` | Values for the launcher's scalar parameters, keyed by name. Python numbers known at trace time; a new value does not recompile |
| `output_positions` | `list[int]` | Buffer-parameter positions in the launcher that are outputs. Default: outputs come last. |
| `input_output_aliases` | `dict[int, int]` | `{input_idx: output_idx}` for in-place mutation |

Returns a `jax.Array` (or list, if `out_shape` is a list).

### `from_jax(array, *, assumed_align=None, use_32bit_stride=False)`

Wrap a `jax.Array` for direct use with `@flyc.jit` functions in eager mode.

## Architecture

How a call becomes a kernel launch, step by step (the data flow and the compilation pipeline):
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Repository layout

```
jax_flydsl/                  the bridge
  flydsl_lib.py              flydsl_call: JAX primitive, launcher signature inspection, XLA lowering
  bridge.py                  builds the C trampoline, registers the XLA custom call
  _flydsl_bridge.c           C trampoline: launches compiled kernels from XLA, no Python on that path
  adapter.py                 from_jax: jax.Array -> FlyDSL via DLPack
  _env.py                    detects ROCM_PATH / LLVM_PATH / XLA_FLAGS on import
  device_utils.py            dtype tables, GPU arch detection
  ops/                       JAX side: one differentiable op per module
    grouped_gemm_bf16.py     grouped_gemm_bf16 + _nt / _nn / _wgrad / _wgrad_accum / _nn_scatter / _nt_scatter
    grouped_gemm_mxfp8.py    grouped_gemm_mxfp8 + _nt / _wgrad; fused MoE MLP pieces:
                             _gate_up, _glu, _nt_glu, pack_glu_columns, unpack_glu_columns
    glu_mlp.py               grouped_glu_down_mxfp8: GLU + down projection in one op
    glu_quant.py             glu_quantize_mxfp8: GLU fused into the MXFP8 quantizer
    quantize_mxfp8.py        quantize_mxfp8, _grouped, _weights, dequantize_mxfp8
    gemm_bf16.py             gemm_bf16 + _nt / _nn / _tn
    swiglu.py                swiglu + _forward / _backward
    flash_attn.py            flash_attn, causal_flash_attn_varlen (causal attention, fwd + bwd)
    _ragged.py               int64 index tables for the kernels (internal)
  kernels/                   FlyDSL side: no JAX imports; mostly the same module names as ops/
    grouped_gemm/            bf16 and MXFP8 grouped GEMM, GLU and row-scatter epilogues, tuned tile configs (*.json)
    quantize/                MXFP8 quantizers, incl. the GLU-fused one
    attention/               ROCm/FlyDSL's gfx950 attention kernels, vendored (see jax_flydsl/THIRD_PARTY_NOTICES.md)
    gemm_bf16.py, swiglu.py  dense GEMM and SwiGLU
    buffer_ops.py            buffer loads/stores; use it when porting a kernel
    gemm_helper.py, prims.py shared helpers
docs/
  ARCHITECTURE.md           how a call becomes a kernel launch (data flow, compilation pipeline)
tests/
  bridge/                    the bridge contract, on tiny kernels from _launchers.py
  kernels/                   one test file per op (test_grouped_gemm_bf16.py, test_glu_quant.py, ...)
benchmarks/
  bench_grouped_gemm.py      grouped GEMM (bf16, MXFP8) vs TransformerEngine CK and XLA ragged_dot
  bench_flash_attn.py        flash attention vs plain XLA attention
  tune_grouped_gemm_mxfp8.py, tune_grouped_gemm_mxfp8_wgrad.py   MXFP8 tile tuners
  model_shapes.py            Qwen3-30B, Mixtral-8x7B, DeepSeek-V3 expert shapes
  bench_utils.py             timing, L2 flush, TFLOP/s
examples/                    vec_add, mul, relu: the smallest "wrap a FlyDSL kernel" examples
setup_env.sh                 one-time setup inside the container
```

A model calls `jax_flydsl.ops.<op>`, which builds a launcher from
`jax_flydsl.kernels.<op>` and runs it through `flydsl_call`; that lowers to an XLA
custom call, and at run time the C trampoline launches the compiled kernel.

> **MaxText integration lives in the ROCm MaxText fork, not here.** This repo is
> the FlyDSL-to-JAX layer only: it binds kernels and stops there. Routing, expert
> sorting and block assembly belong to the model framework, so the fork imports
> `jax_flydsl.ops.grouped_gemm_mxfp8` and drives it from its own MoE layer.

## Tests

The suite is organized around the bridge as the product:

- **`tests/bridge/`** — kernel-agnostic tests of the bridge contract using tiny
  reusable launchers (`tests/_launchers.py`): call basics, scalars, output
  positions, I/O aliasing, dynamic behavior, layout introspection, validation
  errors, the compile cache, the from_jax adapter, per-device dispatch, dtype
  marshalling, and multi-GPU sharding.
- **`tests/kernels/`** (`@pytest.mark.integration`) — correctness tests for the
  ops, one `test_<op>.py` per module in `jax_flydsl/ops/`: the bf16 and MXFP8
  grouped GEMMs with their gradients, MXFP8 quantization, dense bf16 GEMM,
  swiglu and flash attention. Every module here carries the
  marker, so `-m integration` selects exactly this directory.

Shared helpers live in underscore-prefixed modules under `tests/`
(`_numerics` for the error metrics, `_launchers` for the tiny bridge kernels).

Tests skip cleanly (rather than error) when the FlyDSL wheel is absent, and
`@pytest.mark.multi_gpu` tests skip on fewer than 2 visible devices.

```bash
# Run all correctness tests
pytest tests/ -v

# Bridge contract only
pytest tests/bridge -v

# Integration only (vendored kernels)
pytest tests/ -m integration -v

# Run a single test file
python3 -m tests.bridge.test_call_basics
```

## Benchmarks

See [`benchmarks/`](benchmarks/README.md). Run from the repo root with the
`python3 -m` form so imports resolve.

## Known limitations

- The ops run on gfx950 (MI355X) only. The bridge is tested on gfx950.
- `jax.vmap` runs as a loop, one kernel launch per batch element. For speed, fold the batch into the kernel's leading dimension.

## Troubleshooting


| Error                           | Fix                                                               |
| ------------------------------- | ----------------------------------------------------------------- |
| `unable to find ld.lld in PATH` | XLA only searches `LLVM_PATH/bin` (not plain `PATH`). `_env.py` autodetects this on import; if your ROCm tree is nonstandard, export `LLVM_PATH` to the parent of the `bin` that contains `ld.lld` (e.g. `/opt/rocm/llvm` or `/usr/lib/llvm-18`). |
| JAX backend not initialized     | `python3 -m pip install rocm` (a small package the JAX ROCm plugin imports at startup; `setup_env.sh` installs it), and check the `jax-rocm7-plugin` version matches your JAX |
| Kernel compilation fails        | Check `FLYDSL_GPU_ARCH`, if set, matches your GPU (`gfx950` / `gfx942`) |
| `RuntimeError: ... needs gfx950` | The ops need an MI355X; only the bridge runs on gfx942            |
| `C compiler` error on import    | Install one: `apt-get install build-essential`                    |
| OOM on GPU                      | Set `XLA_PYTHON_CLIENT_PREALLOCATE=false`                         |


```bash
# Dump MLIR IR stages for debugging
FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR=/tmp/ir python3 my_script.py
```

## License

Apache 2.0 — see [LICENSE](LICENSE). Code vendored or forked from other projects, with its origin, commit and
license, is listed in [`jax_flydsl/THIRD_PARTY_NOTICES.md`](jax_flydsl/THIRD_PARTY_NOTICES.md).

## Disclaimer

This is an experimental feature/tool and is not part of the official ROCm distribution. It is provided for evaluation and testing purposes only.
