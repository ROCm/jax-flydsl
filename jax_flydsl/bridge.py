# SPDX-License-Identifier: Apache-2.0
"""FlyDSL ↔ XLA bridge: build the C trampoline and register kernels.

Compiles ``_flydsl_bridge.c`` into a per-user cache on first import, registers
it as an XLA custom-call target, and provides the two things lowering needs:
``register_compile()`` for a module's per-device function pointers, and
``make_opaque()`` for the payload describing one call site.

Function pointers live in a C table because an address cannot be serialized;
everything else goes in the payload. The trampoline is the only code running
on XLA's dispatch thread, so no Python is involved at launch.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import struct
import subprocess
import tempfile
import threading
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_BRIDGE_C = _THIS_DIR / "_flydsl_bridge.c"
# Only used when the source is absent (a wheel that ships the .so). With both
# present there is no cheap way to tell if the .so matches, so source wins.
_PREBUILT_SO = _THIS_DIR / "_flydsl_bridge.so"
_CC_FLAGS = ["-shared", "-fPIC", "-O2", "-lpthread", "-ldl"]

_lib: ctypes.CDLL | None = None
_lib_lock = threading.Lock()


def _build_bridge(src: Path) -> Path:
    """Compile the trampoline into the user cache and return its path.

    Keyed by source hash rather than mtime, so a checkout that only moves
    timestamps does not rebuild. cc writes to a temporary and ``os.replace``
    moves it into place, so a concurrent process never sees a partial library.
    """
    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    cache_root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    out = cache_root / "jax-flydsl" / f"_flydsl_bridge-{digest}.so"
    if out.exists():
        return out

    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".so", dir=str(out.parent))
    os.close(fd)
    try:
        try:
            subprocess.check_call(["cc", *_CC_FLAGS, "-o", tmp, str(src)], cwd=str(src.parent))
        except (OSError, subprocess.CalledProcessError) as e:
            raise RuntimeError(
                f"jax-flydsl compiles {src.name} with a C compiler (`cc`) on first use, and that "
                f"failed ({e}). Install one, e.g. `apt-get install build-essential`."
            ) from e
        # mkstemp creates 0600 and cc's rewrite leaves the mode to the umask, so
        # set it rather than inherit whatever the caller's environment implies.
        os.chmod(tmp, 0o755)
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return out


def _ensure_lib() -> ctypes.CDLL:
    global _lib
    if _lib is not None:
        return _lib
    with _lib_lock:
        if _lib is not None:
            return _lib

        if _BRIDGE_C.exists():
            so_path = _build_bridge(_BRIDGE_C)
        elif _PREBUILT_SO.exists():
            so_path = _PREBUILT_SO
        else:
            raise FileNotFoundError(
                f"Bridge source not found: {_BRIDGE_C}\n"
                f"Reinstall jax-flydsl or rebuild from source."
            )

        lib = ctypes.CDLL(str(so_path))

        lib.flydsl_bridge_register.restype = ctypes.c_int
        lib.flydsl_bridge_register.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),  # func_ptrs[n_devices]
            ctypes.c_int,  # n_devices
        ]

        lib.flydsl_bridge_dispatch.restype = None
        lib.flydsl_bridge_dispatch.argtypes = [
            ctypes.c_void_p,  # stream
            ctypes.POINTER(ctypes.c_void_p),  # buffers
            ctypes.c_char_p,  # opaque
            ctypes.c_size_t,  # opaque_len
        ]

        _lib = lib
        return lib


_registered_targets: set[str] = set()
_target_lock = threading.Lock()


def _ensure_xla_target(name: str = "flydsl_kernel_call") -> None:
    """Register the C trampoline as an XLA custom-call target under *name*.

    Each name registers separately so profilers show a per-kernel label. The
    dispatch function behind them is the same; the opaque selects the kernel.
    """
    if name in _registered_targets:
        return
    with _target_lock:
        if name in _registered_targets:
            return

        from jax import ffi as jax_ffi
        from jaxlib import xla_client

        lib = _ensure_lib()
        capsule = jax_ffi.pycapsule(lib.flydsl_bridge_dispatch)
        xla_client.register_custom_call_target(
            name,
            capsule,
            platform="ROCM",
        )
        _registered_targets.add(name)


_limits: dict[str, int] = {}


def _bridge_limit(symbol: str) -> int:
    """Read one of the C bridge's compile-time bounds through an accessor."""
    cached = _limits.get(symbol)
    if cached is not None:
        return cached
    fn = getattr(_ensure_lib(), symbol)
    fn.restype = ctypes.c_int
    fn.argtypes = []
    value = fn()
    _limits[symbol] = value
    return value


def max_args() -> int:
    """Largest ``n_total`` the C bridge's fixed dispatch arrays can hold."""
    return _bridge_limit("flydsl_bridge_max_args")


def max_devices() -> int:
    """Largest number of per-device wrappers a single compile can hold."""
    return _bridge_limit("flydsl_bridge_max_devices")


def max_compiles() -> int:
    """Distinct compiled modules the C table holds over a process lifetime.

    Bounded by unique kernels, not by call sites.
    """
    return _bridge_limit("flydsl_bridge_max_compiles")


def opaque_magic() -> int:
    """Tag the C side requires at the head of every opaque payload."""
    cached = _limits.get("flydsl_bridge_opaque_magic")
    if cached is not None:
        return cached
    fn = _ensure_lib().flydsl_bridge_opaque_magic
    fn.restype = ctypes.c_uint
    fn.argtypes = []
    value = int(fn())
    _limits["flydsl_bridge_opaque_magic"] = value
    return value


def ensure_target(name: str) -> None:
    """Register *name* as an XLA custom-call target for the C trampoline.

    Names derive from call-site content, so profilers show a per-kernel label
    and a replayed executable fails to resolve rather than dispatching against
    an empty table.
    """
    _ensure_xla_target(name)


def register_compile(func_ptrs: list[int]) -> int:
    """Register one compiled module's per-device host wrappers.

    Args:
        func_ptrs: Wrapper pointers from per-device ExecutionEngines, indexed
            by HIP device ordinal, so ``func_ptrs[d]`` launches on device
            ``d``. A single-element list is the single-GPU case.

    Returns:
        The row index to embed in every opaque built for this module.
    """
    n_devices = len(func_ptrs)
    device_limit = max_devices()
    if n_devices < 1 or n_devices > device_limit:
        raise ValueError(
            f"register_compile: n_devices={n_devices} must be in "
            f"[1, {device_limit}] (C bridge MAX_DEVICES)"
        )
    lib = _ensure_lib()
    func_ptrs_arr = (ctypes.c_void_p * n_devices)(*func_ptrs)
    idx = lib.flydsl_bridge_register(func_ptrs_arr, n_devices)
    if idx == -3:
        raise RuntimeError(
            f"FlyDSL bridge compile table is full ({max_compiles()} entries). "
            f"An entry is consumed per distinct compiled module, so this means "
            f"that many distinct kernel/shape combinations were lowered in one "
            f"process."
        )
    if idx < 0:
        raise RuntimeError(
            f"Failed to register compile in FlyDSL bridge (code {idx})"
        )
    return idx


def make_opaque(
    compile_idx: int,
    is_scalar: list[int],
    scalar_vals: list[int],
    buf_idx: list[int] | None = None,
) -> bytes:
    """Pack a call site's dispatch description into XLA's opaque payload.

    Layout is documented at the top of ``_flydsl_bridge.c``.

    Args:
        compile_idx: Row returned by :func:`register_compile`.
        is_scalar: Per-arg flag; 0 for a buffer from XLA, 1 for a scalar
            carried here.
        scalar_vals: Per-arg scalar value, read only where ``is_scalar`` is 1.
        buf_idx: Per-arg XLA buffer index for non-scalar args. None assumes a
            sequential walk over them. Pass an explicit list to permute XLA's
            buffers into FlyDSL's argument order, e.g. when FlyDSL puts the
            output first but XLA appends it last.
    """
    n_total = len(is_scalar)
    arg_limit = max_args()
    if n_total > arg_limit:
        raise ValueError(
            f"make_opaque: n_total={n_total} exceeds the C bridge "
            f"MAX_ARGS={arg_limit}"
        )
    if len(scalar_vals) != n_total:
        raise ValueError(
            f"scalar_vals length {len(scalar_vals)} != n_total {n_total}"
        )
    if buf_idx is None:
        seq = 0
        buf_idx = []
        for flag in is_scalar:
            buf_idx.append(0 if flag else seq)
            seq += 0 if flag else 1
    elif len(buf_idx) != n_total:
        raise ValueError(f"buf_idx length {len(buf_idx)} != n_total {n_total}")

    return b"".join(
        (
            struct.pack("<Iiii", opaque_magic(), compile_idx, n_total, 0),
            struct.pack(f"<{n_total}i", *is_scalar),
            struct.pack(f"<{n_total}i", *buf_idx),
            struct.pack(f"<{n_total}q", *scalar_vals),
        )
    )


# ---------------------------------------------------------------------------
# HIP device control (for pinning per-device engine module loads)
# ---------------------------------------------------------------------------
# An ExecutionEngine loads its GPU module onto whatever device is current when
# it is built, so flydsl_lib pins device d while building engine d. These
# helpers use the same libamdhip64 the C bridge dlopens.

_hip: ctypes.CDLL | None = None
_hip_lock = threading.Lock()


def _hip_sonames() -> tuple[str, ...]:
    """The soname list the C bridge dlopens, so both halves bind one runtime."""
    fn = _ensure_lib().flydsl_bridge_hip_sonames
    fn.restype = ctypes.POINTER(ctypes.c_char_p)
    fn.argtypes = []
    names = fn()
    out = []
    i = 0
    while names[i]:
        out.append(names[i].decode())
        i += 1
    return tuple(out)


def _hip_lib_opt() -> ctypes.CDLL | None:
    global _hip
    if _hip is not None:
        return _hip
    with _hip_lock:
        if _hip is not None:
            return _hip
        for name in _hip_sonames():
            try:
                lib = ctypes.CDLL(name)
            except OSError:
                continue
            lib.hipGetDevice.restype = ctypes.c_int
            lib.hipGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int)]
            lib.hipSetDevice.restype = ctypes.c_int
            lib.hipSetDevice.argtypes = [ctypes.c_int]
            lib.hipGetDeviceCount.restype = ctypes.c_int
            lib.hipGetDeviceCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
            _hip = lib
            return _hip
    return None


def hip_get_device() -> int | None:
    """Return the current HIP device ordinal, or None if HIP is unavailable."""
    lib = _hip_lib_opt()
    if lib is None:
        return None
    cur = ctypes.c_int(-1)
    if lib.hipGetDevice(ctypes.byref(cur)) != 0:
        return None
    return cur.value


def hip_get_device_count() -> int | None:
    """Return the number of HIP devices this process sees, or None if HIP is unavailable."""
    lib = _hip_lib_opt()
    if lib is None:
        return None
    n = ctypes.c_int(0)
    if lib.hipGetDeviceCount(ctypes.byref(n)) != 0:
        return None
    return n.value


def hip_set_device(device: int) -> bool:
    """Make *device* current on this thread. Returns True on success."""
    lib = _hip_lib_opt()
    if lib is None:
        return False
    return lib.hipSetDevice(int(device)) == 0
