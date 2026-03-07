#!/usr/bin/env bash
# Setup SageAttention environment for Tier 3 benchmarks.
# Creates .venv-sageattention/ with PyTorch cu128 + SageAttention 2 (from source).
# SageAttention 2 is only on the main branch of thu-ml/SageAttention (not on PyPI).
# Uses uv for ~10x faster dependency resolution than pip.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
VENV_DIR="$PROJECT_DIR/.venv-sageattention"
SAGE_CLONE="$PROJECT_DIR/.deps/SageAttention"

echo "=== Setting up SageAttention venv ==="
echo "  Project: $PROJECT_DIR"
echo "  Venv:    $VENV_DIR"

# Create venv with uv
uv venv "$VENV_DIR" --python 3.10

# Install PyTorch cu128 (nightly for SM-120)
VIRTUAL_ENV="$VENV_DIR" uv pip install \
    torch --index-url https://download.pytorch.org/whl/nightly/cu128

# Install triton (needed by SageAttention 2)
VIRTUAL_ENV="$VENV_DIR" uv pip install triton

# Clone SageAttention repo (main branch = SageAttention 2)
mkdir -p "$PROJECT_DIR/.deps"
if [ -d "$SAGE_CLONE" ]; then
    echo "SageAttention repo already cloned, pulling latest..."
    git -C "$SAGE_CLONE" pull
else
    git clone https://github.com/thu-ml/SageAttention.git "$SAGE_CLONE"
fi

# Build and install SageAttention 2 from source
# Parallelise CUDA kernel compilation
export EXT_PARALLEL=4
export NVCC_APPEND_FLAGS="--threads 4"
export MAX_JOBS=8
"$VENV_DIR/bin/pip" install "$SAGE_CLONE" --no-build-isolation

# Install project dependencies
VIRTUAL_ENV="$VENV_DIR" uv pip install \
    transformers accelerate nvidia-ml-py pandas pydantic

# Install project in editable mode
VIRTUAL_ENV="$VENV_DIR" uv pip install -e "$PROJECT_DIR"

echo ""
echo "=== SageAttention venv ready ==="
echo "Activate with: source $VENV_DIR/bin/activate"
echo "Or run with:   $VENV_DIR/bin/python scripts/run_tier3_sage.py"
echo "Smoke test:    $VENV_DIR/bin/python -c 'from sageattention import sageattn; print(\"SageAttention OK\")'"
