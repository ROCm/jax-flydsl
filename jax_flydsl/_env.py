# SPDX-License-Identifier: Apache-2.0
"""Non-destructive ROCm/LLVM environment autodetection, run once at import.

XLA's AMDGPU backend needs ``ld.lld`` (found only under ``LLVM_PATH/bin``) and
the device bitcode dir (``XLA_FLAGS=--xla_gpu_cuda_data_dir=...``). Previously a
sourced ``.flydsl_env`` supplied these. This module derives the same values from
the installed ROCm tree so ``import jax_flydsl`` just works.

Non-destructive: any variable the user already set is left untouched, except a
ROCM_PATH whose tree has no ``llvm/bin/ld.lld`` when another detected root does,
and XLA_FLAGS, which gains ``--xla_gpu_cuda_data_dir`` only when it lacks one and
the bitcode dir exists. The rocm-sdk wheels win over a system ``/opt/rocm-*``.
Silent no-op when ROCm is not present (e.g. CPU-only CI).
"""
from __future__ import annotations

import glob
import importlib.util
import os

_configured = False


def _rocm_sdk_root() -> str | None:
  """The ROCm tree shipped inside TheRock's ``rocm-sdk`` wheels.

  Those images deliberately have no ``/opt/rocm``. Only the ``devel`` wheel
  carries ``amdgcn/bitcode`` and ``lib/llvm/bin/ld.lld``; ``core`` has the
  linker but not the bitcode, so an install with only ``core`` is no use here.
  """
  for pkg in ("_rocm_sdk_devel", "_rocm_sdk_core"):
    try:
      spec = importlib.util.find_spec(pkg)
    except (ImportError, ValueError):
      continue
    for root in (spec.submodule_search_locations or []) if spec else []:
      if os.path.isdir(os.path.join(root, "amdgcn", "bitcode")):
        return root
  return None


def _rocm_root() -> str | None:
  # The rocm-sdk wheels first: when they are installed, JAX's ROCm plugin is built
  # against them, and a system /opt/rocm of another version would mismatch it.
  # shortcut: assumes wheels in the environment are the ones JAX uses; a venv that
  # has them for other reasons but runs a system-ROCm JAX must export ROCM_PATH.
  sdk = _rocm_sdk_root()
  if sdk:
    return sdk
  for cand in sorted(glob.glob("/opt/rocm-*"), reverse=True) + ["/opt/rocm"]:
    if os.path.isdir(cand):
      return cand
  return None


def _has_mlir_lld(root: str | None) -> bool:
  return bool(root) and os.access(os.path.join(root, "llvm", "bin", "ld.lld"), os.X_OK)


def _llvm_root(rocm: str | None) -> str | None:
  # LLVM_PATH is the dir whose bin/ holds ld.lld. A /opt/rocm tree puts it under
  # llvm/; the rocm-sdk wheels nest it one deeper, under lib/llvm/.
  patterns = []
  if rocm:
    patterns.append(os.path.join(rocm, "llvm", "bin", "ld.lld"))
    patterns.append(os.path.join(rocm, "lib", "llvm", "bin", "ld.lld"))
  patterns += ["/opt/rocm*/llvm/bin/ld.lld", "/usr/lib/llvm-*/bin/ld.lld"]
  for pat in patterns:
    for lld in glob.glob(pat):
      if os.access(lld, os.X_OK):
        return os.path.dirname(os.path.dirname(os.path.realpath(lld)))
  return None


def configure() -> None:
  """Set ROCM_PATH / LLVM_PATH / PATH if unset (or ROCM_PATH if broken), add the XLA bitcode dir. Idempotent."""
  global _configured
  if _configured:
    return
  _configured = True

  rocm = os.environ.get("ROCM_PATH")
  found = _rocm_root()
  # FlyDSL's MLIR links with $ROCM_PATH/llvm/bin/ld.lld. rocm/jax images set
  # ROCM_PATH to _rocm_sdk_core, which has no llvm/, so prefer a root that does.
  if not rocm or (not _has_mlir_lld(rocm) and _has_mlir_lld(found)):
    rocm = found
    if rocm:
      os.environ["ROCM_PATH"] = rocm

  llvm = os.environ.get("LLVM_PATH") or _llvm_root(rocm)
  if llvm and "LLVM_PATH" not in os.environ:
    os.environ["LLVM_PATH"] = llvm

  # Appended rather than set-if-unset, so other XLA flags the user exported keep it.
  flags = os.environ.get("XLA_FLAGS", "")
  bitcode = f"{rocm}/amdgcn/bitcode"
  if rocm and "--xla_gpu_cuda_data_dir" not in flags and os.path.isdir(bitcode):
    os.environ["XLA_FLAGS"] = f"{flags} --xla_gpu_cuda_data_dir={bitcode}".strip()

  if llvm:
    llvm_bin = os.path.join(llvm, "bin")
    path = os.environ.get("PATH", "")
    if llvm_bin not in path.split(os.pathsep):
      os.environ["PATH"] = os.pathsep.join([llvm_bin, path]) if path else llvm_bin
