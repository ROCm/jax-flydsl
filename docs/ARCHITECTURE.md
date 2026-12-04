# Architecture

How a `flydsl_call` becomes a kernel launch: the data flow, then the compilation pipeline. Read this to
work on the bridge itself; to use it or to port a kernel you do not need it.

The bridge never calls torch: `JaxTensorAdaptor` infers MLIR types from JAX arrays via DLPack, and a minimal C trampoline handles XLA dispatch. (FlyDSL imports torch at load time, so it still has to be installed.) FlyDSL source is not modified; kernel builders are imported as-is.

## Data flow

```
flydsl_call(*jax_arrays, kernel=launcher, out_shape=..., scalars=..., output_positions=...)
  → inspect.signature(launcher.func)         # classify params: buffer / scalar / stream
  → build arg map: which XLA buffer feeds each FlyDSL arg, plus scalar values
  → flydsl_call_p.bind(...)                  # JAX primitive

  [jit mode — at XLA compile time]
  → _lowering()
    → build_module(launcher, *dummies, **scalars)   # emit FLIR MLIR via JaxTensorAdaptor
    → MlirCompiler.compile(module)                  # FLIR → ROCDL → LLVM → AMDGCN → HSACO
    → CompiledArtifact → func_ptr                   # host wrapper from ExecutionEngine
    → register_compile(func_ptrs)                   # addresses only, one row per module
    → make_opaque(compile_idx, is_scalar,           # layout + scalars + permutation
                  scalar_vals, buf_idx)             # travel in the payload itself
    → jax.ffi.ffi_lowering(                         # emit XLA custom_call
        "flydsl_<name>_<hash>",                     # per-call-site profiling name
        backend_config=opaque)

  [eager mode — outside jax.jit]
  → def_impl  →  xla.apply_primitive(flydsl_call_p)   # one-shot JIT and run

  [GPU runtime — every call after compilation]
  → XLA invokes flydsl_bridge_dispatch(stream, buffers, opaque)
    → C trampoline parses opaque → permutes XLA buffers via buf_idx[]
                                 → injects scalars and stream
    → calls func[dev](packed)    → HSACO kernel runs on GPU
```

Kernels are compiled once per unique MLIR hash and cached for the process lifetime.
Only the compiled function pointers live in the C table, because an address is the
one thing a payload cannot carry. Everything that varies per call site — the scalar
values, which arguments are scalars, the buffer permutation — is serialized into the
custom call's `opaque`, so two call sites can never be served each other's data.

## Compilation pipeline

```
Python: kernel factory(**metaparams) → @flyc.jit JitFunction
        │
        ▼  build_module() — JaxTensorAdaptor provides MLIR types via DLPack
   MLIR Module (gpu, arith, scf, memref, fly dialects)
        │
        ▼  MlirCompiler.compile()
   ┌────────────────────────────────────────────────┐
   │  gpu-kernel-outlining                          │
   │  fly-canonicalize                              │
   │  fly-layout-lowering                           │
   │  convert-fly-to-rocdl                          │
   │  canonicalize + cse                            │
   │  gpu.module(convert-gpu-to-rocdl{...})         │
   │  rocdl-attach-target{chip=gfxNNN}              │
   │  gpu-to-llvm → convert-arith/func-to-llvm     │
   │  gpu-module-to-binary{format=fatbin}           │
   └────────────────────────────────────────────────┘
        │
        ▼  CompiledArtifact → func_ptr (host wrapper, one per device)
   register_compile(func_ptrs)  →  compile_idx
        │
        ▼  C table row: function pointers only
   make_opaque(compile_idx, is_scalar, scalar_vals, buf_idx)
        │
        ▼  16 + 16*n_total bytes, magic-tagged
   jax.ffi.ffi_lowering("flydsl_<name>_<hash>", opaque=payload)
        │
        ▼  At GPU runtime: XLA calls flydsl_bridge_dispatch()
           → parse opaque → repack buffers + scalars + stream → func[dev](packed)
           → HSACO kernel executes on GPU
```
