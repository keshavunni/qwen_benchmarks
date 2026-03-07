#!/usr/bin/env bash
# Extended vLLM experiments (E1–E4) for RTX 5070 coverage gaps.
# Run from project root: bash scripts/run_tier2_vllm_extended.sh
set -euo pipefail

VLLM_PY="$(dirname "$0")/../.venv-vllm/bin/python"
SCRIPT="$(dirname "$0")/run_tier2_vllm.py"

if [ ! -f "$VLLM_PY" ]; then
    echo "ERROR: .venv-vllm not found. Run: bash envs/setup_vllm.sh"
    exit 1
fi

echo "============================================================"
echo "E1: vLLM — CUDA Graphs (currently untested on SM-120)"
echo "============================================================"

echo "--- E1a: FP8 with CUDA graphs ---"
"$VLLM_PY" "$SCRIPT" \
    --cuda-graphs --precision fp8 \
    --batch-sizes 1 8 32 64 \
    --prompt-lengths short medium long \
    --iterations 10 --warmup 5 \
    || echo ">>> E1a FAILED (CUDA graphs likely unsupported on SM-120)"

echo ""
echo "--- E1b: FP16 with CUDA graphs ---"
"$VLLM_PY" "$SCRIPT" \
    --cuda-graphs --precision fp16 \
    --batch-sizes 1 4 8 \
    --prompt-lengths short medium long \
    --iterations 10 --warmup 5 \
    || echo ">>> E1b FAILED (CUDA graphs likely unsupported on SM-120)"

echo ""
echo "============================================================"
echo "E2: vLLM — Decode-Only (output_tokens=1)"
echo "============================================================"

"$VLLM_PY" "$SCRIPT" \
    --output-tokens 1 \
    --precision fp16 fp8 \
    --batch-sizes 1 4 8 32 64 \
    --prompt-lengths short \
    --iterations 20 --warmup 10

echo ""
echo "============================================================"
echo "E3: vLLM — Extended Context Length"
echo "============================================================"

echo "--- E3a: max_model_len=4096, FP8 ---"
"$VLLM_PY" "$SCRIPT" \
    --max-model-len 4096 --precision fp8 \
    --batch-sizes 1 8 32 64 128 \
    --prompt-lengths short long \
    --iterations 10 --warmup 5

echo ""
echo "--- E3b: max_model_len=8192, FP8 ---"
"$VLLM_PY" "$SCRIPT" \
    --max-model-len 8192 --precision fp8 \
    --batch-sizes 1 8 32 \
    --prompt-lengths short long \
    --iterations 10 --warmup 5

echo ""
echo "============================================================"
echo "E4: vLLM — Consistent gpu_mem_util=0.95, FP16"
echo "============================================================"

"$VLLM_PY" "$SCRIPT" \
    --gpu-mem-util 0.95 --precision fp16 \
    --batch-sizes 1 4 8 64 128 256 \
    --prompt-lengths short medium long \
    --iterations 10 --warmup 5

echo ""
echo "============================================================"
echo "All vLLM extended experiments complete."
echo "Results in: results/tier2/runs/"
echo "============================================================"
