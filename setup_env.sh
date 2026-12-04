#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 The jax-flydsl Authors.
# Setup jax-flydsl inside the rocm/jax container.
#   docker run ... rocm/jax:rocm7.14-jax0.10.0-py3.12 bash
#   bash <repo>/setup_env.sh
#
# Wheel-based: FlyDSL ships a self-contained PyPI wheel (bundles LLVM/MLIR +
# the compiled dialect), so there is NO LLVM-from-source build. The FlyDSL
# device kernels are forked in-tree under jax_flydsl/kernels/, so there is NO
# runtime FlyDSL checkout either.
#
# What this installs (in order):
#   [1] apt: build-essential (cc, for the C bridge .so)
#   [2] rocm Python stub  -- JAX ROCm plugin startup dependency
#   [3] flydsl wheel (range from pyproject.toml)  -- compiler + dialect + bundled MLIR (no build)
#   [4] PyTorch (CPU-only)  -- FlyDSL's jit_argument.py does `import torch`
#   [5] pip install -e jax-flydsl (--no-deps: never clobber the image's jax/jaxlib+rocm)
#   [6] pytest, to run tests/
#
# No .flydsl_env to source: jax_flydsl/_env.py autodetects ROCM_PATH / LLVM_PATH
# / XLA_FLAGS from the installed ROCm tree at import time, so `import jax_flydsl`
# just works.
#
# Relocatable: paths derive from this script's location.

set -euo pipefail

# --- paths (relocatable) -----------------------------------------------------
JAXFLYDSL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY_DOT=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")

# Always install into the interpreter this script probes with. TheRock's base
# image puts a different Python's pip first on PATH, so a bare `pip install`
# lands in an interpreter that has neither jax nor a matching flydsl wheel.
PIP="python3 -m pip"

# --- FlyDSL requirement: read from pyproject.toml so it lives in one place ---
FLYDSL_SPEC="$(grep -oE '"flydsl[^"]*"' "${JAXFLYDSL_DIR}/pyproject.toml" | head -1 | tr -d '"')"

echo "=== jax-flydsl setup (Python ${PY_DOT}, ${FLYDSL_SPEC}) ==="
echo "    repo: ${JAXFLYDSL_DIR}"

# [1] System tools: build-essential for `cc` (jax_flydsl/bridge.py compiles
#     _flydsl_bridge.c into a .so on first use).
if ! command -v cc >/dev/null 2>&1; then
    apt-get update -qq && apt-get install -y build-essential
fi

# [2] ROCm Python stub (required by the JAX ROCm plugin at startup)
python3 -c "import rocm" 2>/dev/null || ${PIP} install rocm -q

# [3] FlyDSL compiler wheel. Self-contained (bundles its own LLVM/MLIR + the
#     compiled dialect) -- no source build, no LLVM hash, no CMake.
echo "[3] Installing ${FLYDSL_SPEC} (wheel)..."
${PIP} install -q "${FLYDSL_SPEC}"

# [4] PyTorch (CPU-only) -- FlyDSL's jit_argument.py does an unconditional
#     `import torch` at module load. CPU build avoids GPU-context conflicts with
#     the JAX ROCm plugin (~200MB vs ~2GB).
python3 -c "import torch" 2>/dev/null || \
    ${PIP} install torch --index-url https://download.pytorch.org/whl/cpu -q

# [5] jax-flydsl itself. --no-deps so pip can NEVER pull/upgrade jax or jaxlib
#     over the image's matched jax/jaxlib+rocm build (that's the #1 way to break
#     the GPU backend). jax is provided by the rocm/jax base image.
${PIP} install -e "${JAXFLYDSL_DIR}" --no-deps -q

# [6] pytest for tests/ (the [tests] extra, without pulling jax).
python3 -c "import pytest" 2>/dev/null || ${PIP} install -q "pytest>=7.0"

echo ""
echo "Done ($(python3 -c 'import flydsl; print("flydsl", flydsl.__version__)')). No env to source — just:"
echo "  python3 -c 'import jax_flydsl'"
