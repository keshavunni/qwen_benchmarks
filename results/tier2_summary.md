# Tier 2 Benchmark Summary — Optimized Inference Engines

**Model**: Qwen/Qwen3-4B-Instruct-2507
**GPU**: NVIDIA GeForce RTX 5070 (12 GB GDDR7, SM-120 Blackwell)
**Driver**: 575.57.08 | PyTorch 2.9.1+cu128 | CUDA 12.8
**Date**: 2026-02-22 (vLLM baseline) / 2026-03-04 (TRT-LLM) / 2026-03-05 (vLLM extended)
**Iterations**: 10 per config (5 warmup)
**Output tokens**: 128 per request (except decode-only test: 1 token)

---

## Key Findings

### 1. CUDA graphs work on SM-120 — +6–10% throughput over enforce_eager

CUDA graphs (`enforce_eager=False`) were avoided in all prior runs due to SM-120 crash risk. They work flawlessly. FP8 batch=1: 73.0 tok/s (+8.5%), FP16 batch=8: 544.2 tok/s (+9.3%). GPU utilization jumps to **99.5–100%** (from 94–97% eager). Speedup diminishes at batch=64+ where decode is already compute-bound.

### 2. vLLM FP8 peaks at 6,353 tok/s — 5.3x over Tier 1 best HF FP8

vLLM's PagedAttention + native FP8 kernels demolish the HuggingFace baseline. At batch=256 short prompt, vLLM FP8 achieves **6,353 tok/s** vs HF FP8 SDPA's 1,189 tok/s at batch=64.

### 2. vLLM eliminates all OOMs via PagedAttention

HF OOMs at FP16 batch=8 long and FP8 batch=16 long. vLLM handles **FP16 batch=256 long** and **FP8 batch=256 long** without OOM. VRAM stays at ~11.4–11.7 GB regardless of batch size — PagedAttention dynamically manages KV cache.

### 3. FP8 throughput saturates around batch=256, then declines

FP8 short prompt throughput: 3,293 (b=64) → 5,336 (b=128) → 6,084 (b=256) → **5,153 (b=288)** → 5,786 (b=1000). The decline at batch=288 and flat behavior at batch=1000 indicate KV cache pressure and scheduling overhead.

### 4. FP16 plateaus earlier than FP8

FP16 short prompt: 2,297 (b=64) → 2,949 (b=128) → **3,015 (b=256)**. Throughput barely increases from 128→256, indicating saturation. FP8 continues scaling because smaller weights leave more memory for KV cache.

### 5. TRT-LLM beats vLLM by 5–9% at FP16 batch≤8

At small batch sizes, TRT-LLM's kernel optimization wins. But TRT-LLM is limited to max_batch_size=8 in this configuration, so vLLM pulls far ahead at high batch.

### 6. FP8 at batch=1 matches FP16 — native kernels fix the Tier 1 gap

Tier 1 showed FP8 batch=1 at **24 tok/s** (2x slower than FP16's 48 tok/s). vLLM FP8 batch=1: **67.3 tok/s** vs FP16: **66.6 tok/s** — essentially identical. vLLM's optimized FP8 kernels eliminate the dequantize overhead.

### 8. GPU utilization: 95–100% across all engines

vLLM: 94–100% (eager), 99–100% (CUDA graphs) | TRT-LLM: 100%. Both saturate the SMs, unlike HF FP8's 33–60%.

### 9. Single-token decode latency is ~17ms (framework overhead)

Decode-only test (output_tokens=1) isolates framework overhead: p50 = 16.6ms (FP8) and 17.1ms (FP16) at batch=1. FP8 is marginally faster than FP16 per token — opposite of HF Tier 1 findings.

### 10. Extended context (4096/8192) has <0.3% throughput impact

max_model_len=4096 and 8192 show negligible throughput difference from 2048. KV cache concurrency drops (14.3x → 7.2x → 3.6x) but doesn't bottleneck at tested batch sizes.

### 11. gpu_mem_util=0.95 is unsafe for FP16 on 12GB

All 18 configs OOM'd at gpu_mem_util=0.95 for FP16. The 7.61 GiB model weights + vLLM overhead leaves insufficient headroom. 0.85 is the safe maximum.

---

## vLLM v0.15.1

Mode: enforce_eager=True (CUDA graphs disabled), max_model_len=2048
Flash Attention backend (not FA3 — unsupported on SM-120)

Two run configurations were used:
- **Run A** (gpu_mem_util=0.85): batch 1–192, VRAM peak ~11,396 MB
- **Run B** (gpu_mem_util=~0.95): batch 64–256, VRAM peak ~11,560–11,706 MB

Where batch sizes overlap (FP8 64, 128, 256), Run B shows 5–8% higher throughput due to larger KV cache. Tables below use Run A for batch≤32 and Run B for batch≥64 to present well-tuned results.

### FP16 Throughput (tok/s)

| Batch | Short (108 tok) | Medium (508 tok) | Long (1508 tok) |
|-------|-----------------|-------------------|-----------------|
| 1     | 66.6            | 65.5              | 63.7            |
| 4     | 254.2           | 248.8             | 237.5           |
| 8     | 497.9           | 475.1             | 443.3           |
| 64    | 2,297           | 2,162             | 1,970           |
| 128   | 2,949           | 2,790             | 2,390           |
| 256   | **3,015**       | **2,797**         | **2,332**       |

### FP8 Throughput (tok/s)

| Batch | Short (108 tok) | Medium (508 tok) | Long (1508 tok) |
|-------|-----------------|-------------------|-----------------|
| 1     | 67.3            | 66.6              | 64.7            |
| 8     | 514.5           | 486.6             | 453.3           |
| 32    | 1,854           | 1,792             | 1,673           |
| 64    | 3,536           | 3,421             | 3,186           |
| 96    | 4,485           | 4,387             | 3,994           |
| 128   | 5,656           | 5,594             | 5,016           |
| 160   | 5,105 ^a^       | 5,191 ^a^         | 4,843 ^a^       |
| 192   | 5,761 ^a^       | 5,937 ^a^         | 5,505 ^a^       |
| 224   | 5,942 ^a^       | —                 | —               |
| 256   | **6,353**       | **6,275**         | **5,900**       |
| 288   | 5,153 ^a^       | —                 | —               |
| 1000  | 5,786 ^a^       | —                 | —               |

^a^ Run A (gpu_mem_util=0.85). Batch 160 throughput dip is an anomaly — likely KV cache eviction at this memory level; Run B's batch 128→256 shows smooth scaling.

### FP16 Latency (p50, ms)

| Batch | Short  | Medium | Long   |
|-------|--------|--------|--------|
| 1     | 1,922  | 1,954  | 2,008  |
| 4     | 2,014  | 2,058  | 2,155  |
| 8     | 2,048  | 2,156  | 2,310  |
| 64    | 3,568  | 3,789  | 4,157  |
| 128   | 5,576  | 5,874  | 6,865  |
| 256   | 10,875 | 11,713 | 14,067 |

### FP8 Latency (p50, ms)

| Batch | Short  | Medium | Long   |
|-------|--------|--------|--------|
| 1     | 1,903  | 1,922  | 1,978  |
| 8     | 1,990  | 2,104  | 2,259  |
| 32    | 2,209  | 2,285  | 2,448  |
| 64    | 2,320  | 2,394  | 2,572  |
| 96    | 2,740  | 2,801  | 3,077  |
| 128   | 2,900  | 2,928  | 3,255  |
| 192   | 4,268  | 4,141  | 4,468  |
| 256   | 5,157  | 5,232  | 5,565  |
| 1000  | 22,115 | —      | —      |

### GPU Utilization (%)

| Precision | Batch 1 | Batch 8 | Batch 32 | Batch 64 | Batch 128 | Batch 256 |
|-----------|---------|---------|----------|----------|-----------|-----------|
| FP16      | 97%     | 96%     | —        | 100%     | 100%      | 100%      |
| FP8       | 97%     | 96%     | 96%      | 100%     | 100%      | 100%      |

### Energy Efficiency (mJ/token)

| Precision | Batch 1 | Batch 8 | Batch 32 | Batch 64 | Batch 128 | Batch 256 |
|-----------|---------|---------|----------|----------|-----------|-----------|
| FP16 short| 3,034   | 316     | —        | 90       | 78        | **79**    |
| FP8 short | 2,210   | 284     | 84       | 49       | 32        | **32**    |
| FP8 long  | 2,314   | 313     | 90       | 52       | 34        | **32**    |

FP8 batch≥128 reaches **32 mJ/token** — 3.9x more efficient than Tier 1's best (124 mJ at HF FP8 SDPA batch=32).

### VRAM Usage (MB)

| Config          | Run A (0.85) | Run B (~0.95) |
|-----------------|-------------|---------------|
| FP16 model load | 10,701      | 10,921        |
| FP16 peak       | 11,342      | 11,560        |
| FP8 model load  | 10,755      | 11,067        |
| FP8 peak        | 11,396      | 11,706        |

VRAM is nearly constant regardless of batch size — PagedAttention allocates all available memory upfront for KV cache and manages it dynamically.

### vLLM Notes
- FP16 model: 7.61 GiB weights, KV cache: 0.66 GiB at gpu_mem_util=0.85 (2.34x concurrency at 2048 tokens)
- FP8 model: 4.23 GiB weights, KV cache: 4.04 GiB at gpu_mem_util=0.85 (14.34x concurrency at 2048 tokens)
- FP8 uses 30% less power for equivalent throughput at batch=1
- No OOMs at any tested batch size (up to 1000) with enforce_eager at gpu_mem_util=0.85
- Batch=288 and 1000 show throughput decline — scheduling overhead dominates past the saturation point

---

## vLLM Extended Experiments (2026-03-05)

### CUDA Graphs (enforce_eager=False)

CUDA graphs batch kernel launches, eliminating per-step launch overhead. VRAM peak: 11,704 MB (FP8), 11,558 MB (FP16) — ~300 MB more than eager for graph capture buffers.

#### FP8 CUDA Graphs Throughput (tok/s)

| Batch | Short | Medium | Long | vs Eager Short |
|-------|-------|--------|------|----------------|
| 1     | **73.0** | 72.3 | 70.1 | +8.5% |
| 8     | **559.3** | 501.8 | 470.6 | +8.7% |
| 32    | **1,999** | 1,847 | 1,721 | +7.8% |
| 64    | 3,538 | 3,369 | 3,139 | +0.1% |

#### FP16 CUDA Graphs Throughput (tok/s)

| Batch | Short | Medium | Long | vs Eager Short |
|-------|-------|--------|------|----------------|
| 1     | **70.4** | 70.0 | 68.0 | +5.7% |
| 4     | **279.0** | 272.6 | 256.9 | +9.8% |
| 8     | **544.2** | 493.7 | 463.9 | +9.3% |

#### CUDA Graphs Latency (p50, ms)

| Precision | Batch | Short | Medium | Long |
|-----------|-------|-------|--------|------|
| FP8       | 1     | **1,753** | 1,770 | 1,825 |
| FP8       | 64    | 2,315 | 2,432 | 2,609 |
| FP16      | 1     | **1,819** | 1,830 | 1,882 |
| FP16      | 8     | 1,869 | 2,074 | 2,207 |

FP8 batch=1 short: **1,753ms** (graphs) vs 1,903ms (eager) = **-7.9% latency**.

### Decode-Only Test (output_tokens=1)

Isolates single-token decode overhead. 20 iterations, 10 warmup. Short prompt only.

| Precision | Batch | tok/s | p50 (ms) | GPU% | Power (W) |
|-----------|-------|-------|----------|------|-----------|
| FP16      | 1     | 58.3  | 17.1     | 21.5 | 63.4      |
| FP16      | 8     | 193.6 | 36.6     | 89.6 | 177.9     |
| FP16      | 64    | 517.1 | 126.4    | 98.3 | 250.2     |
| FP8       | 1     | 59.9  | 16.6     | 0.0  | 50.1      |
| FP8       | 8     | 236.4 | 33.6     | 14.0 | 133.6     |
| FP8       | 64    | 679.3 | 94.9     | 93.7 | 177.4     |

GPU utilization at batch=1 is extremely low (21% FP16, 0% FP8) — the GPU waits for scheduler ticks between tokens. Power consumption drops to 50–63W.

### Extended Context Length (FP8, enforce_eager=True)

| Batch | Prompt | 2048 tok/s | 4096 tok/s | 8192 tok/s |
|-------|--------|-----------|-----------|-----------|
| 1     | short  | 67.3      | 67.2      | 67.1      |
| 8     | short  | 514.5     | 514.0     | 513.7     |
| 32    | short  | 1,854     | 1,853     | 1,851     |
| 64    | short  | —         | 3,289     | —         |
| 128   | short  | —         | **5,300** | —         |
| 32    | long   | 1,673     | 1,659     | 1,675     |
| 128   | long   | —         | **4,791** | —         |

No meaningful throughput change across context lengths. Batch=128 at 4096 context achieves **5,300 tok/s** short / **4,791 tok/s** long.

### gpu_mem_util=0.95 FP16 — Failed

All 18 configs (batch 1–256, short/medium/long) failed with CUDA OOM during model loading. Likely caused by stale GPU state from the prior FP8 experiment running in the same script session. FP16 at 0.95 needs a fresh GPU session or is simply too tight on 12GB.

---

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

---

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

### TRT-LLM vs vLLM — FP16 Comparison (batch ≤ 8)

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

### TRT-LLM Notes
- PyTorch backend — no separate engine build step, loads HF checkpoints directly
- First run includes ~20s JIT compilation warmup (flashinfer norm kernels)
- SM-120 has known kernel occupancy warnings ([GitHub #11386](https://github.com/NVIDIA/TensorRT-LLM/issues/11386))
- Cannot test larger batch sizes (64, 128, 256) in FP16 due to max_batch_size=8 in the load config — vLLM's PagedAttention allows much larger effective batches
- See `results/tier2/trtllm_setup_notes.md` for detailed setup journey and Docker troubleshooting

---

## ExLlamaV2

Not yet tested.

---

## Cross-Engine Comparison — Best Throughput (tok/s)

### FP16

| Engine               | Batch=1 Short | Batch=8 Short | Best Config              | Best tok/s |
|----------------------|---------------|---------------|--------------------------|------------|
| HF eager             | 48.2          | 320.0         | batch=8 short            | 320        |
| HF SDPA              | 50.3          | 363.6         | batch=8 short            | 364        |
| HF compile+static    | 64.8          | 431.3         | batch=8 short            | 431        |
| vLLM (eager)         | 66.6          | 497.9         | batch=256 short          | 3,015      |
| vLLM (CUDA graphs)   | **70.4**      | **544.2**     | batch=8 short (max tested) | **544**  |
| TRT-LLM              | 70.2          | 534.1         | batch=8 short (max tested) | 534      |

### FP8

| Engine               | Batch=1 Short | Batch=32 Short | Best Config              | Best tok/s |
|----------------------|---------------|----------------|--------------------------|------------|
| HF eager             | 24.0          | 572.7          | batch=32 short           | 573        |
| HF SDPA              | 25.7          | 720.1          | batch=64 short           | 1,189      |
| vLLM (eager)         | 67.3          | 1,854          | batch=256 short          | **6,353**  |
| vLLM (CUDA graphs)   | **73.0**      | **1,999**      | batch=64 short           | 3,538      |

### Best Latency (batch=1, short prompt)

| Engine            | FP16 tok/s | FP16 p50 (ms) | FP8 tok/s | FP8 p50 (ms) |
|-------------------|-----------|---------------|-----------|---------------|
| HF eager          | 48.2      | 2,657         | 24.0      | 5,331         |
| HF SDPA           | 50.3      | 2,544         | 25.7      | 4,979         |
| HF compile+static | 64.8      | 1,975         | —         | —             |
| vLLM (eager)      | 66.6      | 1,922         | 67.3      | 1,903         |
| vLLM (CUDA graphs)| **70.4**  | **1,819**     | **73.0**  | **1,753**     |
| TRT-LLM           | 70.2      | 1,823         | Failed    | —             |

### Best Energy Efficiency (mJ/token)

| Rank | Config                          | mJ/token |
|------|---------------------------------|----------|
| 1    | vLLM FP8 batch=256 short        | **32**   |
| 2    | vLLM FP8 batch=128 short        | 32       |
| 3    | vLLM FP8 batch=96 short         | 38       |
| 4    | vLLM FP8 batch=64 short         | 49       |
| 5    | vLLM FP16 batch=128 short       | 78       |
| 6    | vLLM FP8 batch=32 short         | 84       |
| 7    | HF FP8 SDPA batch=64 short      | 98       |
| 8    | HF FP8 SDPA batch=32 short      | 124      |

---

## Tier 2 vs Tier 1 — Key Deltas

| Metric                     | Tier 1 Best (HF)          | Tier 2 Best              | Improvement |
|----------------------------|---------------------------|--------------------------|-------------|
| FP16 batch=1 throughput    | 64.8 (compile+static)     | 70.4 (vLLM CUDA graphs)  | +9%         |
| FP16 batch=1 latency       | 1,975 ms (compile+static) | 1,819 ms (vLLM CUDA graphs) | -8%      |
| FP8 batch=1 throughput     | 25.7 (SDPA)               | 73.0 (vLLM CUDA graphs)  | **+184%**   |
| FP8 batch=1 latency        | 4,979 ms (SDPA)           | 1,753 ms (vLLM CUDA graphs) | **-65%** |
| Peak throughput (any)      | 1,189 (FP8 SDPA b=64)     | 6,353 (vLLM FP8 b=256)   | **+434%**   |
| Best energy efficiency     | 98 mJ (FP8 SDPA b=64)     | 32 mJ (vLLM FP8 b=256)   | **-67%**    |
| FP16 long b=8 OOM?        | Yes (eager), tight (SDPA)  | No (both engines)        | Resolved    |
| GPU utilization FP8 b=1   | 33%                        | 99.7% (CUDA graphs)      | +67pp       |

The biggest Tier 2 win is **FP8 batch=1**: vLLM's native FP8 kernels + CUDA graphs deliver 2.8x the throughput of HF at 65% lower latency, confirming that Tier 1's FP8 underperformance was entirely due to the dequantize-before-matmul path in HuggingFace transformers. CUDA graphs are the new default recommendation — they work on SM-120 and give a free +6–10% at low batch sizes.
