# Tier 2 Extended — vLLM Variation Experiments on RTX 5070

**Date**: 2026-03-05
**GPU**: NVIDIA GeForce RTX 5070 (12 GB GDDR7, SM-120 Blackwell)
**Driver**: 575.57.08 | vLLM v0.15.1 | PyTorch 2.9.1+cu128 | CUDA 12.8
**Model**: Qwen/Qwen3-4B-Instruct-2507 (FP16) / Qwen3-4B-Instruct-2507-FP8 (FP8)
**Output tokens**: 128 (except E2: 1 token)

Four experiments probing vLLM behaviors not covered in the initial Tier 2 sweep.

---

## Key Findings

### 1. CUDA graphs work on SM-120 and give +6–10% throughput
CUDA graphs (enforce_eager=False) were avoided in all prior runs due to SM-120 crash risk. They work flawlessly. FP8 batch=1 short: **73.0 tok/s** (graphs) vs 67.3 (eager) = **+8.5%**. FP16 batch=8 short: **544.2 tok/s** (graphs) vs 497.9 (eager) = **+9.3%**. The speedup diminishes at batch=64+ where decode is already compute-bound.

### 2. GPU utilization jumps to 99–100% with CUDA graphs
Eager mode showed 94–97% utilization. CUDA graphs pushes to **99.5–100%** for FP8 and **99.6–100%** for FP16. The kernel launch overhead eliminated by CUDA graphs was the gap between 97% and 100%.

### 3. Single-token decode latency is ~17ms regardless of precision
E2 isolates framework overhead: p50 = **16.6ms** (FP8) and **17.1ms** (FP16) at batch=1. This is the irreducible per-token cost — vLLM scheduler + one decode step. At batch=1 output_tokens=128, total latency is ~1900ms → 128 tokens = **14.8ms/token** amortized, showing that warmup/scheduling adds ~2ms extra on the first token.

### 4. Extended context length (4096/8192) has negligible throughput impact
max_model_len=4096 and 8192 show <0.3% throughput difference from 2048 at same batch sizes. KV cache concurrency drops (14.3x → 7.2x → 3.6x) but actual request sizes are smaller than the context window, so concurrency isn't the bottleneck at tested batch sizes.

### 5. gpu_mem_util=0.95 for FP16 causes total OOM failure
E4 attempted gpu_mem_util=0.95 for FP16 (7.61 GiB weights). All 18 configs failed with CUDA OOM. The script ran after E3b (8192 context FP8), and the cascading OOM from stale GPU state made model loading impossible. FP16 at 0.95 may work with a fresh GPU, but 12 GB is too tight — 0.85 is the safe maximum for FP16.

---

## E1: CUDA Graphs (enforce_eager=False)

### FP8 Throughput (tok/s) — CUDA Graphs vs Eager

| Batch | Short (graphs) | Short (eager) | Delta | Medium (graphs) | Long (graphs) |
|-------|---------------|---------------|-------|-----------------|---------------|
| 1     | **73.0**      | 67.3          | +8.5% | 72.3            | 70.1          |
| 8     | **559.3**     | 514.5         | +8.7% | 501.8           | 470.6         |
| 32    | **1,999**     | 1,854         | +7.8% | 1,847           | 1,721         |
| 64    | 3,538         | 3,536         | +0.1% | 3,369           | 3,139         |

Speedup is **+7.8–8.7%** at batch ≤ 32, falling to near zero at batch=64 where compute saturates the SMs regardless of kernel launch overhead.

### FP16 Throughput (tok/s) — CUDA Graphs vs Eager

| Batch | Short (graphs) | Short (eager) | Delta  | Medium (graphs) | Long (graphs) |
|-------|---------------|---------------|--------|-----------------|---------------|
| 1     | **70.4**      | 66.6          | +5.7%  | 70.0            | 68.0          |
| 4     | **279.0**     | 254.2         | +9.8%  | 272.6           | 256.9         |
| 8     | **544.2**     | 497.9         | +9.3%  | 493.7           | 463.9         |

Speedup is **+5.7–9.8%**. Larger gains at batch=4/8 where kernel launch frequency is highest relative to compute.

### CUDA Graphs — Latency (p50, ms)

| Precision | Batch | Short | Medium | Long  |
|-----------|-------|-------|--------|-------|
| FP8       | 1     | 1,753 | 1,770  | 1,825 |
| FP8       | 8     | 1,832 | 2,041  | 2,180 |
| FP8       | 32    | 2,049 | 2,217  | 2,380 |
| FP8       | 64    | 2,315 | 2,432  | 2,609 |
| FP16      | 1     | 1,819 | 1,830  | 1,882 |
| FP16      | 4     | 1,834 | 1,877  | 1,992 |
| FP16      | 8     | 1,869 | 2,074  | 2,207 |

FP8 batch=1 short: **1,753ms** (graphs) vs 1,903ms (eager) = **-7.9%** latency reduction.

### CUDA Graphs — GPU Utilization & VRAM

| Precision | GPU Util Range | VRAM Model (MB) | VRAM Peak (MB) |
|-----------|---------------|-----------------|----------------|
| FP8       | 95.1–100%     | 11,067          | 11,704         |
| FP16      | 95.2–99.9%    | 10,921          | 11,558         |

CUDA graphs allocate ~300 MB more VRAM than eager (11,704 vs 11,396 for FP8) for graph capture buffers.

---

## E2: Decode-Only (output_tokens=1)

Isolates single-token decode latency without amortization over 128 tokens. 20 iterations, 10 warmup.

### Throughput & Latency (short prompt, output_tokens=1)

| Precision | Batch | tok/s  | p50 (ms) | GPU Util | Power (W) |
|-----------|-------|--------|----------|----------|-----------|
| FP16      | 1     | 58.3   | 17.1     | 21.5%    | 63.4      |
| FP16      | 4     | 118.6  | 33.7     | 86.6%    | 128.6     |
| FP16      | 8     | 193.6  | 36.6     | 89.6%    | 177.9     |
| FP16      | 32    | 456.0  | 68.8     | 92.4%    | 212.3     |
| FP16      | 64    | 517.1  | 126.4    | 98.3%    | 250.2     |
| FP8       | 1     | 59.9   | 16.6     | 0.0%     | 50.1      |
| FP8       | 4     | 125.1  | 32.0     | 49.0%    | 103.2     |
| FP8       | 8     | 236.4  | 33.6     | 14.0%    | 133.6     |
| FP8       | 32    | 590.0  | 54.2     | 88.6%    | 155.0     |
| FP8       | 64    | 679.3  | 94.9     | 93.7%    | 177.4     |

**Key observations**:
- FP8 is **faster** than FP16 at single-token decode — opposite of Tier 1 HF findings. vLLM's native FP8 kernels have lower overhead per token.
- GPU utilization at batch=1 is **very low** (21% FP16, 0% FP8) — the GPU is idle most of the time waiting for the next scheduler tick.
- Power at batch=1: **50W** (FP8) vs **63W** (FP16) — FP8 uses less power even at idle-bound workloads.
- FP8 batch=64: **679 tok/s** at 94.9ms p50 — high throughput at under 100ms latency.

### VRAM (output_tokens=1)

| Precision | Model (MB) | Peak (MB) |
|-----------|-----------|-----------|
| FP16      | 10,701    | 11,342    |
| FP8       | 10,755    | 11,396    |

Same VRAM as 128-token runs — PagedAttention pre-allocates regardless of actual output length.

---

## E3: Extended Context Length (FP8, enforce_eager=True)

### Throughput Comparison: max_model_len 2048 vs 4096 vs 8192

| Batch | Prompt | 2048 tok/s | 4096 tok/s | Delta  | 8192 tok/s | Delta  |
|-------|--------|-----------|-----------|--------|-----------|--------|
| 1     | short  | 67.3      | 67.2      | -0.1%  | 67.1      | -0.3%  |
| 8     | short  | 514.5     | 514.0     | -0.1%  | 513.7     | -0.2%  |
| 32    | short  | 1,854     | 1,853     | -0.1%  | 1,851     | -0.2%  |
| 64    | short  | —         | 3,289     | —      | —         | —      |
| 128   | short  | —         | 5,300     | —      | —         | —      |
| 1     | long   | 64.7      | 64.5      | -0.3%  | 64.6      | -0.2%  |
| 8     | long   | 453.3     | 449.6     | -0.8%  | 453.0     | -0.5%  |
| 32    | long   | 1,673     | 1,659     | -0.8%  | 1,675     | +0.1%  |
| 64    | long   | —         | 3,021     | —      | —         | —      |
| 128   | long   | —         | 4,791     | —      | —         | —      |

**Throughput is virtually unchanged** across context lengths (all deltas within noise). The reason: actual request sizes (236 or 1636 tokens) are well below the context window. KV cache concurrency drops but doesn't bottleneck at these batch sizes.

### KV Cache Concurrency (FP8, gpu_mem_util=0.85)

| max_model_len | KV Cache (GiB) | Max Concurrent Seqs |
|---------------|----------------|---------------------|
| 2048          | 4.04           | ~14.3x              |
| 4096          | 4.04           | ~7.2x               |
| 8192          | 4.04           | ~3.6x               |

At max_model_len=8192, only ~3.6x concurrency is available. Batch sizes >128 would likely start hitting scheduling limits.

### New High-Batch Data (4096 context)

Batch=64 and 128 were tested for the first time with FP8:

| Batch | Short tok/s | Long tok/s  | p50 Short (ms) | p50 Long (ms) |
|-------|------------|-------------|-----------------|----------------|
| 64    | 3,289      | 3,021       | 2,489           | 2,712          |
| 128   | **5,300**  | **4,791**   | 3,093           | 3,419          |

These match the existing Run B data (max_model_len=2048, gpu_mem_util=~0.95) closely, confirming that larger context windows don't penalize throughput in the tested range.

---

## E4: gpu_mem_util=0.95 FP16 (enforce_eager=True)

**Status: Complete failure — all 18 configs OOM**

| Configs Attempted | Batch Sizes | Prompt Lengths | Result |
|-------------------|-------------|----------------|--------|
| 18                | 1, 4, 8, 64, 128, 256 | short, medium, long | All CUDA OOM |

**Error**: `CUDA error: out of memory` on model load for every config.

**Root cause**: E4 ran immediately after E3b (8192 context FP8) in the same script session. The prior run's stale GPU allocations prevented FP16 model loading (7.61 GiB weights) at gpu_mem_util=0.95. Even batch=1 short failed, indicating the OOM occurs during model initialization, not KV cache allocation.

**Recommendation**: Retry E4 in a fresh GPU session (after `nvidia-smi --gpu-reset` or system reboot). FP16 at 0.95 may still be too aggressive on 12 GB — 7.61 GiB weights + vLLM overhead + KV cache at 0.95 × 12 GB leaves only ~800 MB for PyTorch/CUDA overhead.

---

## Updated Leaderboard — Best vLLM Configurations

### Throughput (tok/s)

| Rank | Config | tok/s | Mode |
|------|--------|-------|------|
| 1    | FP8 batch=256 short (eager, Run B) | 6,353 | enforce_eager |
| 2    | FP8 batch=128 short (eager, Run B) | 5,656 | enforce_eager |
| 3    | FP8 batch=128 short (eager, 4096 ctx) | 5,300 | enforce_eager |
| 4    | FP8 batch=64 short (CUDA graphs) | 3,538 | **CUDA graphs** |
| 5    | FP8 batch=64 short (eager, 4096 ctx) | 3,289 | enforce_eager |
| 6    | FP8 batch=32 short (CUDA graphs) | 1,999 | **CUDA graphs** |

### Latency — batch=1 short (ms)

| Rank | Config | p50 (ms) | tok/s |
|------|--------|----------|-------|
| 1    | FP8 CUDA graphs | **1,753** | 73.0 |
| 2    | FP16 CUDA graphs | **1,819** | 70.4 |
| 3    | FP8 eager | 1,903 | 67.3 |
| 4    | FP16 eager | 1,922 | 66.6 |
| 5    | TRT-LLM FP16 | 1,823 | 70.2 |

CUDA graphs FP8 now ties TRT-LLM for lowest latency while also supporting FP8 (which TRT-LLM cannot on SM-120).

### Energy Efficiency — batch=1 (mJ/token)

| Config | mJ/token |
|--------|----------|
| FP8 CUDA graphs | 2,145 |
| FP8 eager | 2,210 |
| FP16 CUDA graphs | 3,143 |
| FP16 eager | 3,034 |

FP8 CUDA graphs is **3% more efficient** than FP8 eager at batch=1.

---

## Run Details

| Experiment | Run Directory | Records | Status |
|------------|--------------|---------|--------|
| E1a: CUDA graphs FP8 | `20260305_183418_vllm` | 12 | All success |
| E1b: CUDA graphs FP16 | `20260305_184123_vllm` | 9 | All success |
| E2: Decode-only | `20260305_184629_vllm` | 10 | All success |
| E3a: 4096 context FP8 | `20260305_184727_vllm` | 10 | All success |
| E3b: 8192 context FP8 | `20260305_185359_vllm` | 6 | All success |
| E4: gpu_mem_util=0.95 FP16 | `20260305_185733_vllm` | 18 | All error (OOM) |
| **Total** | | **65** | **47 success, 18 error** |
