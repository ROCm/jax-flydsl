# Copyright 2025 The jax-flydsl Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Core JAX ↔ FlyDSL integration.

Defines ``flydsl_call_p``, a JAX primitive that lowers a ``@flyc.jit`` kernel
into an XLA custom call dispatched through ``_flydsl_bridge.c``. MLIR types are
inferred from JAX arrays via DLPack (adapter.py), so torch is never needed.

``flydsl_call`` binds the primitive once per trace, ``_lowering`` compiles and
packs the call site once per unique shape, and the C trampoline launches once
per execution.
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
import inspect
import struct
import threading
from typing import Any

import jax
import numpy as np
from jax._src import core
from jax.interpreters import batching, mlir
from jax.interpreters import xla as _xla
from jax.extend.core import Primitive

# FlyDSL's jit_argument.py imports torch at module level, which calls hipInit().
# Force JAX's HIP init first to avoid a double-init rocprofiler abort.
try:
    jax.devices("gpu")
except RuntimeError:
    pass

from flydsl._mlir import ir
from flydsl._mlir.dialects import func as func_dialect
from flydsl.compiler.backends import get_backend
from flydsl.compiler.jit_argument import convert_to_jit_arguments
from flydsl.compiler.jit_function import MlirCompiler, _ensure_stream_arg
from flydsl.compiler.jit_executor import CompiledArtifact
from flydsl.compiler.kernel_function import (
    CompilationContext,
    create_gpu_module,
    get_gpu_module_body,
)

# FlyDSL >= 0.1.8 renamed these protocol helpers (fly_types -> get_ir_types,
# fly_construct -> construct_from_ir_values) with identical signatures. Import
# under the old local names so the call sites below stay version-agnostic.
try:
    from flydsl.compiler.protocol import (
        get_ir_types as fly_types,
        construct_from_ir_values as fly_construct,
    )
except ImportError:  # FlyDSL <= 0.1.6
    from flydsl.compiler.protocol import fly_construct, fly_types

from jax_flydsl.adapter import _JAX_FLOAT8_DTYPES, ensure_registered
from jax_flydsl.bridge import (
    ensure_target,
    register_compile,
    make_opaque,
    max_devices,
    hip_get_device,
    hip_get_device_count,
    hip_set_device,
)

# Register jax.Array with FlyDSL's JitArgumentRegistry at import time.
ensure_registered()

# ---------------------------------------------------------------------------
# Compilation cache (shared across all flydsl_call invocations)
# ---------------------------------------------------------------------------

# Keyed on the MLIR hash alone, which is what determines the generated code.
# Scalars, argument layout and buffer permutation ride in the opaque payload
# instead: two calls differing only in a scalar hash identically here, so
# nothing call-specific may be reached through this key.
_COMPILE_CACHE: dict[str, tuple[str, int]] = {}
# Kept alive forever: the C table holds raw pointers into their JIT'd code.
_ARTIFACTS: list[CompiledArtifact] = []
# Guards the cache and _ARTIFACTS. Held across compilation, so concurrent
# tracing of the same kernel waits rather than compiling it twice.
_CACHE_LOCK = threading.Lock()


def _local_device_count() -> int:
    """HIP device count, clamped to the C bridge's MAX_DEVICES.

    The C bridge picks a wrapper by the HIP ordinal that owns the buffers, so
    load one per HIP device, not per JAX device: a process may see more GPUs
    than JAX uses. Falls back to JAX's count, then 1.
    """
    n = hip_get_device_count()
    if not n:
        try:
            n = len([d for d in jax.local_devices() if d.platform != "cpu"])
        except Exception:
            n = 0
    return max(1, min(n, max_devices()))


def _compile_for_all_devices(mlir_module, mlir_key: str) -> tuple[str, int]:
    """Compile once, load onto every local device, register one table row.

    Returns ``(func_name, compile_idx)``. Callers hold ``_CACHE_LOCK``.
    """
    cached = _COMPILE_CACHE.get(mlir_key)
    if cached is not None:
        return cached

    func_name = _func_name_from_module(mlir_module)
    with ir.Context():
        compiled = MlirCompiler.compile(mlir_module)

    # An engine loads its GPU module onto whatever device is current when it is
    # built, so pin device d while building engine d.
    n_devices = _local_device_count()
    saved_device = hip_get_device()
    func_ptrs: list[int] = []
    try:
        for d in range(n_devices):
            if n_devices > 1:
                hip_set_device(d)
            artifact = CompiledArtifact(compiled, func_name)
            func_exe = artifact._get_func_exe()  # builds engine + loads module
            func_ptrs.append(ctypes.cast(func_exe, ctypes.c_void_p).value)
            _ARTIFACTS.append(artifact)
    finally:
        if saved_device is not None:
            hip_set_device(saved_device)

    compile_idx = register_compile(func_ptrs)
    _COMPILE_CACHE[mlir_key] = (func_name, compile_idx)
    return func_name, compile_idx


@functools.lru_cache(maxsize=1)
def _dummy_device():
    """Device for the shape/dtype-only placeholders ``build_module`` reads.

    Under ``shard_map`` every mesh axis is Manual, so anything inferring its
    sharding from the ambient mesh -- ``jnp.zeros``, even with ``device=`` --
    asserts before it can allocate. Placing explicitly avoids that.
    """
    gpus = [d for d in jax.local_devices() if d.platform != "cpu"]
    return gpus[0] if gpus else jax.local_devices()[0]


def _pointer_elem_types():
    """numpy dtype name -> FlyDSL Numeric class, for fx.Pointer params."""
    import flydsl.expr as fx

    return {
        "float32": fx.Float32,
        "float64": fx.Float64,
        "float16": fx.Float16,
        "bfloat16": fx.BFloat16,
        "int8": fx.Int8,
        "int16": fx.Int16,
        "int32": fx.Int32,
        "int64": fx.Int64,
        "uint8": fx.Uint8,
        "uint16": fx.Uint16,
        "uint32": fx.Uint32,
        "uint64": fx.Uint64,
    }


def _pointer_placeholder(dtype):
    """Build-time stand-in for a launcher param annotated ``fx.Pointer``.

    Only the element type reaches the MLIR signature; the address is filled by
    the custom call at run time, so a null pointer is what gets passed here.
    """
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    np_dtype = np.dtype(dtype)
    if any(np_dtype == fp8 for fp8 in _JAX_FLOAT8_DTYPES):
        numeric = fx.Uint8  # fp8 buffers travel as raw bytes, as in _dummy_array
    else:
        numeric = _pointer_elem_types().get(np_dtype.name)
    if numeric is None:
        raise TypeError(
            f"no FlyDSL element type for pointer param of dtype {np_dtype.name!r}"
        )
    return flyc.from_c_void_p(numeric, 0)


def _dummy_array(shape, dtype):
    """Placeholder carrying only the shape and dtype ``build_module`` reads.

    The fill and the float8 bitcast are staged onto the host because both would
    otherwise inherit the ambient mesh and assert under ``shard_map``. The
    bitcast lands on the same uint8 memref either way.
    """
    host = np.zeros(shape, dtype=dtype)
    if any(host.dtype == fp8 for fp8 in _JAX_FLOAT8_DTYPES):
        host = host.view(np.uint8)
    return jax.device_put(host, _dummy_device())


def _func_name_from_module(mlir_module) -> str:
    with mlir_module.context:
        for op in mlir_module.body.operations:
            if "llvm.emit_c_interface" in op.attributes:
                return str(op.attributes["sym_name"]).strip('"')
    raise RuntimeError("No entry function found in MLIR module")


# ---------------------------------------------------------------------------
# Module builder (compile-only, no kernel execution)
# ---------------------------------------------------------------------------


def build_module(jit_fn, *args, **kwargs):
    """Build an uncompiled MLIR module from a ``@flyc.jit`` function.

    Args:
        jit_fn: A ``@flyc.jit``-decorated JitFunction.
        *args: Concrete arrays or scalars matching its signature. Only shapes
            and dtypes are read; the data is ignored.

    Returns:
        An ``ir.Module`` ready for ``MlirCompiler.compile()``.
    """
    from flydsl.compiler.jit_function import JitFunction

    if not isinstance(jit_fn, JitFunction):
        raise TypeError(
            f"build_module expects a @flyc.jit function, got {type(jit_fn).__name__}"
        )

    underlying = jit_fn.func
    sig = inspect.signature(underlying)
    bound = sig.bind(*args, **kwargs)
    bound.apply_defaults()
    ctx = ir.Context()
    ctx.__enter__()
    try:
        param_names, jit_args, dsl_types, constexpr_values = convert_to_jit_arguments(
            sig, bound
        )
        has_user_stream = _ensure_stream_arg(jit_args)
        ir_types = fly_types(jit_args)

        module = ir.Module.create(loc=ir.Location.unknown(ctx))
        module.operation.attributes["gpu.container_module"] = ir.UnitAttr.get()

        with ir.InsertionPoint(module.body), ir.Location.unknown(ctx):
            backend = get_backend()
            gpu_module = create_gpu_module(
                "kernels", targets=backend.gpu_module_targets()
            )

            func_op = func_dialect.FuncOp(underlying.__name__, (ir_types, []))
            func_op.attributes["llvm.emit_c_interface"] = ir.UnitAttr.get()
            entry_block = func_op.add_entry_block()

            with CompilationContext.create() as comp_ctx:
                comp_ctx.gpu_module_op = gpu_module
                comp_ctx.gpu_module_body = get_gpu_module_body(gpu_module)

                with ir.InsertionPoint(entry_block):
                    ir_args = list(func_op.regions[0].blocks[0].arguments)
                    if not has_user_stream:
                        comp_ctx.stream_arg = ir_args[-1]
                    user_jit_args = jit_args[: len(param_names)]
                    dsl_args = fly_construct(dsl_types, user_jit_args, ir_args)
                    named_args = dict(zip(param_names, dsl_args))
                    named_args.update(constexpr_values)
                    underlying(**named_args)
                    func_dialect.ReturnOp([])
    finally:
        ctx.__exit__(None, None, None)

    return module


# ---------------------------------------------------------------------------
# JAX primitive: launcher signature inspection + lowering
# ---------------------------------------------------------------------------
# Uses inspect.signature() to classify each launcher param by annotation:
#   fx.Tensor → buffer  fx.Int32/Float32/... → scalar  fx.Stream → auto-injected
# The C bridge's buf_idx[] permutes XLA buffers into the launcher's slot
# order, supporting any FlyDSL convention (e.g. output-first or output-middle).

from dataclasses import dataclass

# How each scalar type packs into the bridge's single int64 slot. The kernel
# reads that slot back as its declared type, so a float must be reinterpreted
# to the integer with the *same bit pattern*, never numerically converted.
# Float32 casts unsigned so a negative value cannot sign-extend into the high
# bytes; Float64 fills the int64 exactly.
_SCALAR_BITCAST = {
    "Int32": None,
    "Int64": None,
    "Float32": ("<f", "<I"),
    "Float64": ("<d", "<q"),
}
_SCALAR_TYPES = frozenset(_SCALAR_BITCAST)
_FLOAT_SCALAR_TYPES = frozenset(t for t, c in _SCALAR_BITCAST.items() if c is not None)


def _coerce_scalar(type_name: str, value):
    """Coerce a user-supplied scalar to the Python type its FlyDSL kind expects."""
    return float(value) if type_name in _FLOAT_SCALAR_TYPES else int(value)


def _scalar_to_int64(type_name: str, value) -> int:
    """Reinterpret *value* as the int64 bit-pattern the C bridge stores.

    Integers pass through; floats are bit-cast so the kernel's ciface wrapper
    reads back the exact float (see ``_SCALAR_BITCAST``).
    """
    fmt = _SCALAR_BITCAST.get(type_name)
    if fmt is None:
        return int(value)
    pack_fmt, unpack_fmt = fmt
    return struct.unpack(unpack_fmt, struct.pack(pack_fmt, float(value)))[0]


@dataclass(frozen=True)
class _LauncherLayout:
    """Per-parameter classification of a @flyc.jit launcher signature."""

    param_names: tuple[str, ...]
    param_kinds: tuple[str, ...]  # 'buffer' | 'scalar' | 'stream' | 'constexpr'
    # Scalar type name (e.g. 'Float32'); 'Pointer' for a buffer the launcher
    # declares as fx.Pointer rather than fx.Tensor; '' otherwise.
    param_types: tuple[str, ...]

    @property
    def n_buffers(self) -> int:
        return sum(1 for k in self.param_kinds if k == "buffer")

    @property
    def n_scalars(self) -> int:
        return sum(1 for k in self.param_kinds if k == "scalar")

    def scalar_types(self) -> dict[str, str]:
        """Map scalar param name -> its FlyDSL type name."""
        return {
            n: t
            for n, k, t in zip(self.param_names, self.param_kinds, self.param_types)
            if k == "scalar"
        }


def _inspect_launcher_layout(launcher) -> _LauncherLayout:
    """Classify each parameter of a ``@flyc.jit`` launcher by its annotation.

    Annotations arrive as class objects (``A: fx.Tensor``), as PEP 563 strings
    (``A: "fx.Tensor"``), or resolved via ``typing.get_type_hints``. All three
    are handled.
    """
    from flydsl.compiler.jit_function import JitFunction

    if not isinstance(launcher, JitFunction):
        raise TypeError(
            f"flydsl_call expects @flyc.jit JitFunction, "
            f"got {type(launcher).__name__}"
        )

    import flydsl.expr as fx
    import typing

    sig = inspect.signature(launcher.func)

    # Try to resolve string annotations via get_type_hints (best-effort).
    try:
        resolved_hints = typing.get_type_hints(launcher.func)
    except Exception:
        resolved_hints = {}

    def _classify(name, ann_obj, ann_raw):
        """Return ``(kind, type_name)`` or raise.

        ``kind`` is 'buffer' | 'scalar' | 'stream' | 'constexpr'; ``type_name`` is the
        FlyDSL scalar type (e.g. 'Int32', 'Float32') for scalars, else ''.
        """
        # Compile-time parameter (e.g. a feature the builder compiled out): not a
        # custom-call operand, so it has no slot in the opaque.
        if ann_obj is not inspect.Parameter.empty and fx.Constexpr.is_constexpr_annotation(ann_obj):
            return "constexpr", ""
        if isinstance(ann_raw, str) and ann_raw.split(".")[-1].strip("\"' ") == "Constexpr":
            return "constexpr", ""
        # Class object check
        if ann_obj is fx.Stream or (
            isinstance(ann_obj, type) and ann_obj.__name__ == "Stream"
        ):
            return "stream", ""
        # Pointer joins Tensor as a buffer: both occupy one pointer slot in the
        # custom call. They differ at build time -- a Pointer param wants a
        # PointerJitArg, not a memref -- so the distinction is kept in the type
        # field. FlyDSL 0.3.x moved several launchers from fx.Tensor to fx.Pointer.
        if ann_obj is fx.Tensor or (
            isinstance(ann_obj, type) and ann_obj.__name__ == "Tensor"
        ):
            return "buffer", ""
        if isinstance(ann_obj, type) and ann_obj.__name__ == "Pointer":
            return "buffer", "Pointer"
        obj_name = getattr(ann_obj, "__name__", None)
        if obj_name in _SCALAR_TYPES:
            return "scalar", obj_name
        # String annotation fallback (PEP 563)
        if isinstance(ann_raw, str):
            s = ann_raw.split(".")[-1].strip("\"' ")
            if s == "Stream":
                return "stream", ""
            if s == "Tensor":
                return "buffer", ""
            if s == "Pointer":
                return "buffer", "Pointer"
            if s in _SCALAR_TYPES:
                return "scalar", s
        # Last-resort heuristic: the parameter name
        if "stream" in name.lower():
            return "stream", ""
        raise TypeError(
            f"Cannot classify launcher param '{name}' with annotation {ann_raw!r}. "
            f"Expected fx.Tensor, fx.Pointer, fx.Stream, or a scalar type "
            f"({', '.join(sorted(_SCALAR_TYPES))})."
        )

    names, kinds, types = [], [], []
    for name, param in sig.parameters.items():
        ann_raw = param.annotation
        ann_obj = resolved_hints.get(name, ann_raw)
        kind, type_name = _classify(name, ann_obj, ann_raw)
        names.append(name)
        kinds.append(kind)
        types.append(type_name)

    return _LauncherLayout(
        param_names=tuple(names),
        param_kinds=tuple(kinds),
        param_types=tuple(types),
    )


flydsl_call_p = Primitive("flydsl_call")
flydsl_call_p.multiple_results = True


@flydsl_call_p.def_abstract_eval
def _abstract_eval(*args, out_shapes, **__):
    # shard_map marks values with a manual axis. A bare ShapedArray drops it,
    # and custom_vjp then rejects the backward. Carry the mark onto outputs.
    base = args[0] if args else None
    mat = getattr(base, "manual_axis_type", None)
    if base is not None and mat is not None and not mat.empty:
        return [base.update(shape=tuple(s.shape), dtype=s.dtype) for s in out_shapes]
    return [core.ShapedArray(s.shape, s.dtype) for s in out_shapes]


# Eager dispatch routes through the JIT/XLA path (same pattern as jax-triton).
flydsl_call_p.def_impl(functools.partial(_xla.apply_primitive, flydsl_call_p))


def _batch(args, dims, **params):
    """vmap as a loop: one launch per batch element, each seeing the unbatched shapes it was built for."""
    mapped = [isinstance(d, int) for d in dims]  # the unmapped marker differs across JAX versions
    xs = [jax.numpy.moveaxis(a, d, 0) for a, d, m in zip(args, dims, mapped) if m]

    def one(batch_slice):
        it = iter(batch_slice)
        return flydsl_call_p.bind(*[next(it) if m else a for a, m in zip(args, mapped)], **params)

    outs = jax.lax.map(one, xs)
    return outs, [0] * len(outs)


batching.primitive_batchers[flydsl_call_p] = _batch


def _lowering(
    ctx,
    *array_args,
    kernel,
    layout,
    output_positions,
    scalar_pairs,
    input_specs,
    output_specs,
    out_shapes,
    input_output_aliases,
    **_,
):
    """Build the call-site payload, compile the MLIR, and emit the custom call."""
    scalars = dict(scalar_pairs)
    scalar_type_by_name = layout.scalar_types()
    output_positions_set = frozenset(output_positions)

    build_kwargs = dict(scalars)
    is_scalar_layout = []  # per FlyDSL slot (excluding stream)
    scalar_vals = []
    buf_idx = []

    # An aliased input shares its output's buffer, so it never gets an input slot.
    aliased = {i for i, _ in input_output_aliases}
    free_inputs = [i for i in range(len(array_args)) if i not in aliased]
    next_output_xla = len(array_args)  # XLA appends outputs after inputs
    next_free_input = 0
    next_output_spec = 0
    stream_param_names = []

    for pos, (name, kind) in enumerate(zip(layout.param_names, layout.param_kinds)):
        if kind == "stream":
            # Auto-injected by the C bridge at runtime; collect names for the
            # build_module placeholders below.
            stream_param_names.append(name)
            continue
        elif kind == "constexpr":
            # The builder compiled this feature out; any value works, the kernel never reads it.
            build_kwargs[name] = 0
            continue
        elif kind == "scalar":
            is_scalar_layout.append(1)
            scalar_vals.append(
                _scalar_to_int64(scalar_type_by_name[name], scalars[name])
            )
            buf_idx.append(0)  # ignored for scalars
        elif kind == "buffer":
            is_scalar_layout.append(0)
            scalar_vals.append(0)
            if pos in output_positions_set:
                shape, dtype = output_specs[next_output_spec]
                buf_idx.append(next_output_xla)
                next_output_spec += 1
                next_output_xla += 1
            else:
                in_idx = free_inputs[next_free_input]
                shape, dtype = input_specs[in_idx]
                buf_idx.append(in_idx)
                next_free_input += 1
            # By name, not position: a launcher may interleave buffers and scalars.
            if layout.param_types[pos] == "Pointer":
                build_kwargs[name] = _pointer_placeholder(dtype)
            else:
                build_kwargs[name] = _dummy_array(shape, dtype)

    # Launchers declaring `stream: fx.Stream` need a placeholder at build time;
    # _ensure_stream_arg swaps it for the real stream slot later.
    if stream_param_names:
        import flydsl.expr as fx

        for sname in stream_param_names:
            build_kwargs.setdefault(sname, fx.Stream(None))

    mlir_module = build_module(kernel, **build_kwargs)

    mlir_asm = mlir_module.operation.get_asm()
    mlir_key = hashlib.sha256(mlir_asm.encode()).hexdigest()

    with _CACHE_LOCK:
        func_name, compile_idx = _compile_for_all_devices(mlir_module, mlir_key)

    opaque = make_opaque(compile_idx, is_scalar_layout, scalar_vals, buf_idx)

    # Per-call-site name: profilers get a useful label, and a replayed
    # executable fails to resolve rather than dispatching against an empty table.
    call_hash = hashlib.sha256(mlir_key.encode() + opaque).hexdigest()
    target_name = f"flydsl_{func_name}_{call_hash[:8]}"
    ensure_target(target_name)
    rule = jax.ffi.ffi_lowering(
        target_name,
        api_version=2,
        backend_config=opaque,
        operand_output_aliases=dict(input_output_aliases),
    )
    return rule(ctx, *array_args)


mlir.register_lowering(flydsl_call_p, _lowering, platform="rocm")


def flydsl_call(
    *array_args: jax.Array,
    kernel,
    out_shape,
    scalars: dict[str, int | float] | None = None,
    output_positions: list[int] | None = None,
    input_output_aliases: dict[int, int] | None = None,
) -> Any:
    """Call a FlyDSL ``@flyc.jit`` launcher from JAX.

    Args:
        *array_args: Input arrays, in the launcher's input order.
        kernel: A ``@flyc.jit`` launcher.
        out_shape: A ``jax.ShapeDtypeStruct``, or a pytree of them, describing
            the outputs.
        scalars: ``{param_name: value}`` for the launcher's scalar parameters
            (``fx.Int32``, ``Int64``, ``Float32``, ``Float64``). Values travel
            in the custom call's opaque payload, so changing one does not
            trigger a recompile.
        output_positions: Which buffer parameters are outputs. Defaults to the
            last ``n_outputs``; pass ``[0]`` for kernels whose output comes
            first.
        input_output_aliases: ``{input_idx: output_idx}`` for in-place ops.

    Returns:
        A JAX array, or the pytree matching *out_shape*.

    Example::

        from examples.vec_add import build_vec_add_module
        out = flydsl_call(
            a, b,
            kernel=build_vec_add_module(N=1024, block=256),
            out_shape=jax.ShapeDtypeStruct((1024,), jnp.float32),
        )
    """
    layout = _inspect_launcher_layout(kernel)

    flat_out, out_tree = jax.tree_util.tree_flatten(out_shape)
    n_inputs = len(array_args)
    n_outputs = len(flat_out)
    # Aliased input doubles as the output buffer → counts once for slot accounting.
    n_aliased = len(input_output_aliases or {})

    if n_inputs + n_outputs - n_aliased != layout.n_buffers:
        raise ValueError(
            f"Launcher has {layout.n_buffers} fx.Tensor parameters, but caller "
            f"provided {n_inputs} inputs + {n_outputs} outputs "
            f"- {n_aliased} aliased = {n_inputs + n_outputs - n_aliased}. "
            f"Counts must match."
        )

    expected_scalar_names = [
        n for n, k in zip(layout.param_names, layout.param_kinds) if k == "scalar"
    ]
    scalars = scalars or {}
    missing = set(expected_scalar_names) - set(scalars)
    if missing:
        raise ValueError(f"flydsl_call: missing scalars: {sorted(missing)}")
    extra = set(scalars) - set(expected_scalar_names)
    if extra:
        raise ValueError(f"flydsl_call: unknown scalar names: {sorted(extra)}")

    # Default convention: outputs are the LAST n_outputs buffer params.
    buffer_positions = [i for i, k in enumerate(layout.param_kinds) if k == "buffer"]
    if output_positions is None:
        output_positions = buffer_positions[-n_outputs:] if n_outputs > 0 else []
    output_positions = tuple(sorted(output_positions))
    if len(output_positions) != n_outputs or len(set(output_positions)) != n_outputs:
        raise ValueError(
            f"flydsl_call: output_positions must name {n_outputs} distinct buffer "
            f"parameters, got {list(output_positions)}"
        )
    not_buffers = [p for p in output_positions if p not in buffer_positions]
    if not_buffers:
        raise ValueError(
            f"flydsl_call: output_positions {not_buffers} are not buffer parameters; "
            f"buffer parameters are at {buffer_positions}"
        )
    for i, o in (input_output_aliases or {}).items():
        if not (0 <= i < n_inputs and 0 <= o < n_outputs):
            raise ValueError(
                f"flydsl_call: input_output_aliases entry {{{i}: {o}}} is out of range "
                f"for {n_inputs} inputs and {n_outputs} outputs"
            )

    input_specs = tuple((tuple(a.shape), a.dtype) for a in array_args)
    output_specs = tuple((tuple(s.shape), s.dtype) for s in flat_out)
    scalar_type_by_name = layout.scalar_types()
    scalar_pairs = tuple(
        (n, _coerce_scalar(scalar_type_by_name[n], scalars[n]))
        for n in expected_scalar_names
    )

    results = flydsl_call_p.bind(
        *array_args,
        kernel=kernel,
        layout=layout,
        output_positions=output_positions,
        scalar_pairs=scalar_pairs,
        input_specs=input_specs,
        output_specs=output_specs,
        out_shapes=tuple(flat_out),
        input_output_aliases=tuple(sorted((input_output_aliases or {}).items())),
    )
    return jax.tree_util.tree_unflatten(out_tree, results)


def flydsl_call_by_name(launcher, *, inputs, outputs, scalars, compiled_out=frozenset()):
    """``flydsl_call`` driven by launcher parameter names, for launchers with many optional parameters.

    ``inputs`` maps buffer-parameter names to arrays and ``outputs`` to ``ShapeDtypeStruct``s. Every
    other buffer parameter (optional pointers the build does not read) gets a one-element placeholder;
    every unlisted scalar is 0. ``compiled_out`` names the ``Constexpr`` parameters a build is allowed
    to have; any other one means the build is not the kernel the caller assumes. Returns
    ``{output name: array}``. ``output_positions`` are indices into the full parameter list, so a
    launcher may interleave buffers and scalars.
    """
    import jax.numpy as jnp

    layout = _inspect_launcher_layout(launcher)
    kinds = dict(zip(layout.param_names, layout.param_kinds))
    for arg, given, kind in (("inputs", inputs, "buffer"), ("outputs", outputs, "buffer"), ("scalars", scalars, "scalar")):
        unknown = sorted(n for n in given if kinds.get(n) != kind)
        if unknown:
            raise ValueError(f"flydsl_call_by_name: {arg} {unknown} are not {kind} parameters of the launcher")
    arrays, out_specs, out_names, out_positions, scalar_values = [], [], [], [], {}
    for pos, (name, kind) in enumerate(zip(layout.param_names, layout.param_kinds)):
        if kind == "buffer":
            if name in outputs:
                out_positions.append(pos)
                out_specs.append(outputs[name])
                out_names.append(name)
            else:
                arrays.append(inputs[name] if name in inputs else jnp.zeros((1,), jnp.int32))
        elif kind == "scalar":
            scalar_values[name] = scalars.get(name, 0)
        elif kind == "constexpr" and name not in compiled_out:
            raise ValueError(f"flydsl_call_by_name: launcher parameter {name!r} is compile-time in this build")
    got = flydsl_call(
        *arrays,
        kernel=launcher,
        out_shape=tuple(out_specs),
        scalars=scalar_values,
        output_positions=out_positions,
    )
    return dict(zip(out_names, got))
