# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 The jax-flydsl Authors.
"""jax_flydsl._env: which ROCm tree import-time detection picks. CPU-only, no GPU or ROCm needed."""

import os

import pytest

from jax_flydsl import _env


def _tree(root, *, lld, bitcode=True):
    """A fake ROCm root with the pieces detection looks at."""
    if lld:
        (root / "llvm" / "bin").mkdir(parents=True)
        (root / "llvm" / "bin" / "ld.lld").write_text("")
        (root / "llvm" / "bin" / "ld.lld").chmod(0o755)
    if bitcode:
        (root / "amdgcn" / "bitcode").mkdir(parents=True)
    return str(root)


@pytest.fixture
def detect(monkeypatch, tmp_path):
    """Run configure() against fake sdk and system trees; returns (ROCM_PATH, XLA_FLAGS)."""

    def run(*, sdk, system, rocm_path=None, xla_flags=None):
        monkeypatch.setattr(_env, "_rocm_sdk_root", lambda: sdk)
        monkeypatch.setattr(_env.glob, "glob", lambda pattern: [system] if system else [])
        monkeypatch.setattr(_env, "_configured", False)
        for var, val in (("ROCM_PATH", rocm_path), ("XLA_FLAGS", xla_flags), ("LLVM_PATH", None)):
            monkeypatch.delenv(var, raising=False)
            if val is not None:
                monkeypatch.setenv(var, val)
        monkeypatch.setenv("PATH", os.environ["PATH"])  # configure() edits PATH; restore it after
        _env.configure()
        return os.environ.get("ROCM_PATH"), os.environ.get("XLA_FLAGS")

    return run


def test_sdk_wheels_win_over_system_rocm(detect, tmp_path):
    sdk = _tree(tmp_path / "sdk", lld=True)
    system = _tree(tmp_path / "opt-rocm-7.2", lld=True)
    assert detect(sdk=sdk, system=system)[0] == sdk


def test_system_rocm_without_wheels(detect, tmp_path):
    system = _tree(tmp_path / "opt-rocm-7.2", lld=True)
    assert detect(sdk=None, system=system)[0] == system


def test_rocm_path_without_linker_is_replaced(detect, tmp_path):
    """The rocm/jax image sets ROCM_PATH to a tree with no llvm/: swap in one that has it."""
    core = _tree(tmp_path / "core", lld=False, bitcode=False)
    sdk = _tree(tmp_path / "sdk", lld=True)
    assert detect(sdk=sdk, system=None, rocm_path=core)[0] == sdk


def test_rocm_path_with_linker_is_kept(detect, tmp_path):
    mine = _tree(tmp_path / "mine", lld=True)
    sdk = _tree(tmp_path / "sdk", lld=True)
    assert detect(sdk=sdk, system=None, rocm_path=mine)[0] == mine


def test_xla_flags_gain_bitcode_dir_alongside_other_flags(detect, tmp_path):
    sdk = _tree(tmp_path / "sdk", lld=True)
    _, flags = detect(sdk=sdk, system=None, xla_flags="--xla_gpu_enable_command_buffer=")
    assert flags == f"--xla_gpu_enable_command_buffer= --xla_gpu_cuda_data_dir={sdk}/amdgcn/bitcode"


def test_xla_flags_untouched_without_bitcode_dir_or_when_set(detect, tmp_path):
    no_bitcode = _tree(tmp_path / "nobc", lld=True, bitcode=False)
    assert detect(sdk=no_bitcode, system=None)[1] is None
    sdk = _tree(tmp_path / "sdk", lld=True)
    assert detect(sdk=sdk, system=None, xla_flags="--xla_gpu_cuda_data_dir=/mine")[1] == "--xla_gpu_cuda_data_dir=/mine"
