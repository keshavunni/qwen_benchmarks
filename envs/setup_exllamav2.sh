#!/usr/bin/env bash
# Setup ExLlamaV2 environment for Tier 2 benchmarks (experimental).
# Creates .venv-exllamav2/ with PyTorch cu128 + ExLlamaV2 + project deps.
# Uses uv for ~10x faster dependency resolution than pip.
# NOTE: ExLlamaV2 has no official SM-120 support. This may fail.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
VENV_DIR="$PROJECT_DIR/.venv-exllamav2"

echo "=== Setting up ExLlamaV2 venv (experimental) ==="
echo "  Project: $PROJECT_DIR"
echo "  Venv:    $VENV_DIR"

# Create venv with uv
uv venv "$VENV_DIR" --python 3.10

# Install PyTorch cu128 (nightly for SM-120)
VIRTUAL_ENV="$VENV_DIR" uv pip install \
    torch --index-url https://download.pytorch.org/whl/nightly/cu128

# Install ExLlamaV2 (may fail to compile on SM-120)
VIRTUAL_ENV="$VENV_DIR" uv pip install exllamav2 \
    || echo "WARNING: ExLlamaV2 install failed. Try building from source."

# Install project dependencies needed by the benchmark harness
VIRTUAL_ENV="$VENV_DIR" uv pip install \
    transformers accelerate nvidia-ml-py pandas pydantic

# Install project in editable mode
VIRTUAL_ENV="$VENV_DIR" uv pip install -e "$PROJECT_DIR"

echo ""
echo "=== ExLlamaV2 venv ready (if install succeeded) ==="
echo "Activate with: source $VENV_DIR/bin/activate"
echo "Or run with:   $VENV_DIR/bin/python scripts/run_tier2_exllamav2.py"
echo "Test with:     python scripts/run_tier2_exllamav2.py --iterations 1 --warmup 0 --prompt-lengths short"
