#!/usr/bin/env bash
# Setup SGLang environment for Tier 2 benchmarks.
# Creates .venv-sglang/ with PyTorch cu128 + SGLang + project deps.
# Uses uv for ~10x faster dependency resolution than pip.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
VENV_DIR="$PROJECT_DIR/.venv-sglang"

echo "=== Setting up SGLang venv ==="
echo "  Project: $PROJECT_DIR"
echo "  Venv:    $VENV_DIR"

# Create venv with uv
uv venv "$VENV_DIR" --python 3.10

# Install PyTorch cu128 (nightly for SM-120)
VIRTUAL_ENV="$VENV_DIR" uv pip install \
    torch --index-url https://download.pytorch.org/whl/nightly/cu128

# Install SGLang with all backends + project dependencies
VIRTUAL_ENV="$VENV_DIR" uv pip install \
    "sglang[all]" transformers accelerate nvidia-ml-py pandas pydantic

# Install project in editable mode
VIRTUAL_ENV="$VENV_DIR" uv pip install -e "$PROJECT_DIR"

echo ""
echo "=== SGLang venv ready ==="
echo "NOTE: SGLang FP8 requires CUDA_HOME pointing to a full CUDA toolkit (for DeepGemm JIT)."
echo "Activate with: source $VENV_DIR/bin/activate"
echo "Or run with:   $VENV_DIR/bin/python scripts/run_tier2_sglang.py"
echo "Test with:     CUDA_HOME=/usr/local/cuda-12.9 python scripts/run_tier2_sglang.py --iterations 1 --warmup 0 --batch-sizes 1 --prompt-lengths short --precision fp8"
