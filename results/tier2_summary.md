# Tier 2 Benchmark Summary — Smoke Tests

**Model**: Qwen/Qwen3-4B-Instruct-2507
**GPU**: NVIDIA GeForce RTX 5070 (12 GB GDDR7, SM-120 Blackwell)
**Driver**: 575.57.08 | PyTorch 2.9.1+cu128 | CUDA 12.8
**Date**: 2026-02-21 / 2026-02-22

## vLLM v0.15.1

Smoke test: `--iterations 1 --warmup 5 --batch-sizes 1 --prompt-lengths short`
Mode: enforce_eager=True (CUDA graphs disabled), max_model_len=2048, gpu_mem_util=0.85

| Precision | Throughput | p50 Latency | VRAM Peak | GPU Util | Power | Energy/tok |
|-----------|-----------|-------------|-----------|----------|-------|------------|
| FP16      | 66.6 tok/s | 1,922 ms   | 11,342 MB | 98%      | 202 W | 3,033 mJ   |
| FP8       | 67.5 tok/s | 1,895 ms   | 11,396 MB | 97%      | 148 W | 2,191 mJ   |

**Notes**:
- FP16 model: 7.61 GiB, KV cache: 0.66 GiB (2.34x concurrency at 2048 tokens)
- FP8 model: 4.23 GiB, KV cache: 4.04 GiB (14.34x concurrency at 2048 tokens)
- FP8 uses 30% less power for equivalent throughput at batch=1
- Flash Attention backend used (not FA3 — unsupported on SM-120)

## SGLang

**Status: Failed — OOM / incompatible on 12 GB**

| Precision | Result | Details |
|-----------|--------|---------|
| FP16      | OOM    | Model load (~7.6 GiB) + SGLang overhead exceeds 12 GB even at mem_fraction=0.60 |
| FP8       | Error  | Model loads (4.2 GiB) but DeepGemm JIT warmup crashes: "Unknown recipe" on SM-120 |

**Root causes**:
- SGLang has higher memory overhead than vLLM (pre-allocated scheduler buffers, radix cache)
- DeepGemm FP8 kernels on Blackwell require JIT compilation via nvcc — needed CUDA_HOME=/usr/local/cuda-12.9 (system nvcc was old 11.5, CUDA 12.9 toolkit files were corrupted)
- Even after fixing nvcc, DeepGemm's SM-120 FP8 path hits "Unknown recipe" — a Blackwell compatibility bug in the current DeepGemm version

## TRT-LLM

Not yet tested.

## ExLlamaV2

Not yet tested.
