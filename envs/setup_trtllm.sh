#!/usr/bin/env bash
# Setup TensorRT-LLM environment for Tier 2 benchmarks.
# Creates .venv-trtllm/ with PyTorch cu128 + TensorRT-LLM + project deps.
# Uses uv for ~10x faster dependency resolution than pip.
#
# NOTE: tensorrt-llm pip install may fail with missing mpi.h or PyTorch C++ ABI
# mismatches. If that happens, use the Docker fallback instead:
#   docker build -t qbench-trtllm -f envs/Dockerfile.trtllm .
#   docker run --gpus all -v $(pwd)/results:/workspace/results \
#       -v $(pwd)/data:/workspace/data \
#       qbench-trtllm python scripts/run_tier2_trtllm.py --precision fp16
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
VENV_DIR="$PROJECT_DIR/.venv-trtllm"

echo "=== Setting up TensorRT-LLM venv ==="
echo "  Project: $PROJECT_DIR"
echo "  Venv:    $VENV_DIR"

# Create venv with uv
uv venv "$VENV_DIR" --python 3.10

# Install PyTorch cu128 (nightly for SM-120)
VIRTUAL_ENV="$VENV_DIR" uv pip install \
    torch --index-url https://download.pytorch.org/whl/nightly/cu128

# Install TensorRT-LLM + project dependencies
# This may fail with mpi.h or ABI errors — see Docker fallback above
VIRTUAL_ENV="$VENV_DIR" uv pip install \
    tensorrt-llm transformers accelerate nvidia-ml-py pandas pydantic

# Install project in editable mode
VIRTUAL_ENV="$VENV_DIR" uv pip install -e "$PROJECT_DIR"

echo ""
echo "=== TensorRT-LLM venv ready ==="
echo "Activate with: source $VENV_DIR/bin/activate"
echo "Or run with:   $VENV_DIR/bin/python scripts/run_tier2_trtllm.py"
echo "Test with:     python scripts/run_tier2_trtllm.py --iterations 1 --warmup 0 --batch-sizes 1 --prompt-lengths short --precision fp16"
