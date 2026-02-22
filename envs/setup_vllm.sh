#!/usr/bin/env bash
# Setup vLLM environment for Tier 2 benchmarks.
# Creates .venv-vllm/ with PyTorch cu128 + vLLM + project deps.
# Uses uv for ~10x faster dependency resolution than pip.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
VENV_DIR="$PROJECT_DIR/.venv-vllm"

echo "=== Setting up vLLM venv ==="
echo "  Project: $PROJECT_DIR"
echo "  Venv:    $VENV_DIR"

# Create venv with uv
uv venv "$VENV_DIR" --python 3.10

# Install PyTorch cu128 (nightly for SM-120)
VIRTUAL_ENV="$VENV_DIR" uv pip install \
    torch --index-url https://download.pytorch.org/whl/nightly/cu128

# Install vLLM (v0.14+ for SM-120 support) + project dependencies
VIRTUAL_ENV="$VENV_DIR" uv pip install \
    "vllm>=0.14.0" transformers accelerate nvidia-ml-py pandas pydantic

# Install project in editable mode
VIRTUAL_ENV="$VENV_DIR" uv pip install -e "$PROJECT_DIR"

echo ""
echo "=== vLLM venv ready ==="
echo "Activate with: source $VENV_DIR/bin/activate"
echo "Or run with:   $VENV_DIR/bin/python scripts/run_tier2_vllm.py"
echo "Test with:     python scripts/run_tier2_vllm.py --iterations 1 --warmup 0 --batch-sizes 1 --prompt-lengths short --precision fp16"
