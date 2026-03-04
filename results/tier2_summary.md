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

## TRT-LLM 1.0.0

**Status: FP16 working, FP8 unsupported on SM-120**

Container: `nvcr.io/nvidia/tensorrt-llm/release:1.0.0` (PyTorch 25.06, driver 575+).
Native pip install not viable (torch version conflicts, MPI ABI mismatches).

### FP16 Results (10 iterations, 5 warmup)

| Batch | Prompt | Throughput | p50 Latency | VRAM Peak | GPU Util | Power |
|-------|--------|-----------|-------------|-----------|----------|-------|
| 1     | short  | 70.2 tok/s | 1,823 ms   | 11,384 MB | 100%     | 223 W |
| 4     | short  | 270.2 tok/s | 1,901 ms  | 11,384 MB | 100%     | 165 W |
| 8     | short  | 534.1 tok/s | 1,920 ms  | 11,384 MB | 100%     | 171 W |
| 1     | medium | 69.6 tok/s | 1,840 ms   | 11,420 MB | 100%     | 227 W |
| 4     | medium | 266.0 tok/s | 1,929 ms  | 11,420 MB | 100%     | 167 W |
| 8     | medium | 519.1 tok/s | 1,974 ms  | 11,420 MB | 100%     | 173 W |
| 1     | long   | 68.5 tok/s | 1,869 ms   | 11,460 MB | 100%     | 227 W |
| 4     | long   | 257.2 tok/s | 1,996 ms  | 11,460 MB | 100%     | 169 W |
| 8     | long   | 484.7 tok/s | 2,115 ms  | 11,460 MB | 100%     | 174 W |

### TRT-LLM vs vLLM — FP16 Comparison

| Batch | Prompt | vLLM (eager) | TRT-LLM | TRT-LLM Advantage |
|-------|--------|-------------|---------|-------------------|
| 1     | short  | 66.6 tok/s  | 70.2    | +5.4% |
| 4     | short  | 254.2       | 270.2   | +6.3% |
| 8     | short  | 497.9       | 534.1   | +7.3% |
| 1     | medium | 65.5        | 69.6    | +6.3% |
| 4     | medium | 248.8       | 266.0   | +6.9% |
| 8     | medium | 475.1       | 519.1   | +9.3% |
| 1     | long   | 63.7        | 68.5    | +7.5% |
| 4     | long   | 237.5       | 257.2   | +8.3% |
| 8     | long   | 443.3       | 484.7   | +9.3% |

TRT-LLM wins by **5-9%** across all FP16 configs, with a larger advantage at longer prompts and bigger batch sizes. TRT-LLM also achieves 100% GPU utilization consistently (vs vLLM's 94-97%).

### FP8 — Failed

```
RuntimeError: Unsupported SM version for FP8 block scaling GEMM
```

TRT-LLM 1.0.0 does not have FP8 GEMM kernels for SM-120 (consumer Blackwell). The `fp8_block_scaling_gemm` op crashes during the first linear layer forward pass. This is the same class of issue as SGLang's DeepGemm "Unknown recipe" — FP8 kernel support for SM-120 is incomplete in both frameworks.

FP8 SM-120 support likely exists in TRT-LLM 1.3.0rc2+, but those containers require driver 590+ (our driver is 575.57.08).

### Notes
- PyTorch backend — no separate engine build step, loads HF checkpoints directly
- First run includes ~20s JIT compilation warmup (flashinfer norm kernels)
- SM-120 has known kernel occupancy warnings ([GitHub #11386](https://github.com/NVIDIA/TensorRT-LLM/issues/11386))
- Cannot test larger batch sizes (64, 128, 256) in FP16 due to max_batch_size=8 in the load config — vLLM's PagedAttention allows much larger effective batches
- See `results/tier2/trtllm_setup_notes.md` for detailed setup journey and Docker troubleshooting

## ExLlamaV2

Not yet tested.
