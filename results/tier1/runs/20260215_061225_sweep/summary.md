# Tier 1 Benchmark Summary — Qwen3-4B on RTX 5070

**Date**: 2026-02-15
**GPU**: NVIDIA GeForce RTX 5070 (12 GB GDDR7, SM-120 Blackwell)
**Model**: Qwen/Qwen3-4B-Instruct-2507 (FP16: 7672 MB, FP8: 4957 MB)
**Driver**: 575.57.08 | **CUDA**: 12.8 | **PyTorch**: 2.7.0+cu128
**Iterations**: 20 per config (5 warmup)
**Output tokens**: 128 per request

---

## Key Findings

### 1. SDPA is the clear winner over eager attention
SDPA consistently outperforms eager across all configs:
- **FP16 batch=8 short**: 364 tok/s (SDPA) vs 320 tok/s (eager) — **+14%**
- **FP16 batch=8 medium**: 287 tok/s (SDPA) vs 209 tok/s (eager) — **+37%**
- **FP16 batch=8 long**: 190 tok/s (SDPA) vs OOM (eager) — SDPA fits, eager doesn't!
- **FP8 batch=32 short**: 720 tok/s (SDPA) vs 573 tok/s (eager) — **+26%**

### 2. FP8 trades per-token speed for batch capacity
At batch=1, FP8 is roughly **2x slower** than FP16:
- FP16 eager batch=1 short: **48.2 tok/s** (2657ms p50)
- FP8 eager batch=1 short: **24.0 tok/s** (5331ms p50)

But FP8's lower VRAM (4957 MB vs 7672 MB) enables much larger batches, so peak throughput is higher:
- **FP8 SDPA batch=32 short: 720 tok/s** (best overall)
- FP16 SDPA batch=8 short: 364 tok/s (best FP16)

### 3. torch.compile has zero effect
Compile time: **0.007s** — the `generate()` path is not being compiled. All torch.compile results are within noise of eager:
- FP16 batch=1 short: 48.1 tok/s (compile) vs 48.2 tok/s (eager)
- FP8 batch=32 short: 575.9 tok/s (compile) vs 572.7 tok/s (eager)

### 4. FP8 GPU utilization is suspiciously low
FP8 only reaches **33-60% GPU utilization** at typical batch sizes, while FP16 stays at **89-95%**. This suggests the FP8 dequantization path is bottlenecked — possibly hitting memory bandwidth or kernel launch overhead rather than compute.

### 5. NVML assert errors cascade after OOM
After an OOM in the torch.compile backend (FP16 long batch=8), all subsequent configs fail with `NVML_SUCCESS == DriverAPI::get()` assert. This is a PyTorch nightly bug with the CUDA caching allocator on SM-120.

---

## Throughput (tok/s)

### FP16

| Backend | Batch | Short (108 tok) | Medium (508 tok) | Long (1508 tok) |
|---------|-------|-----------------|-------------------|------------------|
| eager   | 1     | 48.2            | 45.0              | 37.8             |
| eager   | 4     | 173.0           | 140.5             | 80.2             |
| eager   | 8     | 320.0           | 208.8             | **OOM**          |
| sdpa    | 1     | 50.3            | 48.9              | 44.5             |
| sdpa    | 4     | 192.3           | 169.0             | 130.4            |
| sdpa    | 8     | **363.6**       | **286.8**         | **190.1**        |
| compile | 1     | 48.1            | 45.0              | 37.9             |
| compile | 4     | 173.8           | 140.6             | 80.3             |
| compile | 8     | 320.4           | 209.5             | NVML error       |

### FP8

| Backend | Batch | Short (108 tok) | Medium (508 tok) | Long (1508 tok) |
|---------|-------|-----------------|-------------------|------------------|
| eager   | 1     | 24.0            | 23.7              | 22.4             |
| eager   | 4     | 93.7            | 90.2              | 61.3             |
| eager   | 8     | 183.2           | 149.1             | **OOM**          |
| eager   | 16    | 354.6           | 216.5             | OOM              |
| eager   | 32    | 572.7           | 278.7             | OOM              |
| sdpa    | 1     | 25.7            | 26.1              | 25.3             |
| sdpa    | 4     | 102.5           | 97.6              | 87.3             |
| sdpa    | 8     | 201.4           | 182.7             | 140.7            |
| sdpa    | 16    | 395.6           | 314.3             | **OOM**          |
| sdpa    | 32    | **720.1**       | **460.9**         | OOM              |
| compile | 1     | 24.3            | 23.9              | 22.4             |
| compile | 4     | 95.4            | 90.8              | 61.5             |
| compile | 8     | 188.4           | 150.0             | NVML error       |
| compile | 16    | 357.7           | 217.4             | NVML error       |
| compile | 32    | 575.9           | 279.4             | NVML error       |

---

## Latency (p50, ms)

### FP16

| Backend | Batch | Short | Medium | Long  |
|---------|-------|-------|--------|-------|
| eager   | 1     | 2657  | 2844   | 3389  |
| eager   | 4     | 2958  | 3642   | 6382  |
| eager   | 8     | 3202  | 4904   | OOM   |
| sdpa    | 1     | 2544  | 2616   | 2864  |
| sdpa    | 4     | 2662  | 3030   | 3926  |
| sdpa    | 8     | 2816  | 3562   | 5378  |

### FP8

| Backend | Batch | Short | Medium | Long  |
|---------|-------|-------|--------|-------|
| eager   | 1     | 5331  | 5401   | 5713  |
| eager   | 4     | 5446  | 5676   | 8354  |
| eager   | 8     | 5585  | 6855   | OOM   |
| eager   | 16    | 5773  | 9446   | OOM   |
| eager   | 32    | 7148  | 14698  | OOM   |
| sdpa    | 1     | 4979  | 4904   | 5057  |
| sdpa    | 4     | 4936  | 5252   | 5868  |
| sdpa    | 8     | 5103  | 5587   | 7278  |
| sdpa    | 16    | 5148  | 6520   | OOM   |
| sdpa    | 32    | 5678  | 8883   | OOM   |

---

## Time to First Token (TTFT, ms)

| Precision | Backend | Batch | Short | Medium | Long |
|-----------|---------|-------|-------|--------|------|
| FP16      | eager   | 1     | 27    | 81     | 381  |
| FP16      | sdpa    | 1     | 26    | 75     | 215  |
| FP16      | eager   | 8     | 125   | 705    | OOM  |
| FP16      | sdpa    | 8     | 120   | 592    | 1880 |
| FP8       | eager   | 1     | 63    | 101    | 391  |
| FP8       | sdpa    | 1     | 60    | 94     | 226  |
| FP8       | sdpa    | 32    | 515   | 2524   | OOM  |

TTFT scales linearly with input length. SDPA has slightly lower TTFT than eager, especially for long prompts.

---

## VRAM Usage (MB)

| Precision | Model Weights | Short b=1 | Short b=8 | Short b=32 | Medium b=8 | Long b=8 |
|-----------|--------------|-----------|-----------|------------|------------|----------|
| FP16      | 7672         | 7718      | 7986      | N/A (OOM)  | 8920       | 10291*   |
| FP8       | 4957         | 5003      | 5266      | 6162       | 6203       | 7575     |

\* FP16 long batch=8 only fits with SDPA (10291 MB); eager OOMs at 11002 MB.

---

## GPU Utilization (%)

| Precision | Backend | Batch 1 | Batch 4 | Batch 8 | Batch 16 | Batch 32 |
|-----------|---------|---------|---------|---------|----------|----------|
| FP16      | eager   | 89%     | 89%     | 90%     | —        | —        |
| FP16      | sdpa    | 90%     | 89%     | 90%     | —        | —        |
| FP8       | eager   | 33%     | 37%     | 40%     | 49%      | 60%      |
| FP8       | sdpa    | 33%     | 35%     | 37%     | 43%      | 50%      |

FP8 utilization is dramatically lower than FP16 — the dequantize + matmul kernels are not saturating the SMs.

---

## Energy Efficiency (mJ/token)

| Config                        | Energy/Token |
|-------------------------------|-------------|
| FP8 SDPA batch=32 short      | **124 mJ**  |
| FP8 SDPA batch=16 short      | 187 mJ      |
| FP8 eager batch=32 short     | 213 mJ      |
| FP8 SDPA batch=32 medium     | 277 mJ      |
| FP8 SDPA batch=8 short       | 328 mJ      |
| FP16 SDPA batch=8 short      | 378 mJ      |
| FP16 eager batch=8 short     | 457 mJ      |
| FP16 eager batch=1 long      | 4870 mJ     |

Higher batch + shorter prompts + FP8 = best energy efficiency. The 40x spread (124 vs 4870 mJ) shows how much batching and quantization matter.

---

## Error Summary

| Backend    | Precision | Config            | Status     | Detail                                |
|------------|-----------|-------------------|------------|---------------------------------------|
| hf-eager   | fp16      | long batch=8      | OOM        | 11002 MB peak                         |
| hf-eager   | fp8       | long batch=8+     | OOM        | 10944 MB peak                         |
| hf-sdpa    | fp8       | long batch=16+    | OOM        | 9906-9942 MB peak                     |
| hf-compile | fp16      | long batch=8      | NVML error | Cascading assert after previous OOM   |
| hf-compile | fp8       | long batch=8+     | NVML error | Cascading assert after previous OOM   |

---

## Recommendations for Tier 2

1. **Use SDPA as baseline** — it's strictly better than eager with zero configuration
2. **FP8 is only worthwhile at batch >= 8** — below that, FP16 SDPA gives better latency
3. **Investigate FP8 underutilization** — 33% GPU util at batch=1 is a red flag; vLLM/SGLang may handle FP8 better with their custom kernels
4. **Skip torch.compile** for Tier 2 comparisons — it adds nothing on SM-120 for `generate()`
5. **Long prompts (1500 tok) are VRAM-constrained** — even FP8 OOMs at batch=16; Tier 2 engines with PagedAttention (vLLM, SGLang) should handle this better
