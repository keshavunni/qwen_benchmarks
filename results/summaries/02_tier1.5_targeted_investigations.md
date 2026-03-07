# Tier 1.5 Investigation Summary — Targeted Experiments

**Date**: 2026-02-21
**GPU**: NVIDIA GeForce RTX 5070 (12 GB GDDR7, SM-120 Blackwell)
**Model**: Qwen/Qwen3-4B-Instruct-2507
**Driver**: 575.57.08 | **CUDA**: 12.8 | **PyTorch**: 2.11.0+cu128 | **transformers**: 5.1.0
**Iterations**: 10 per config (5 warmup)

Three targeted experiments run before Tier 2 to close gaps from Tier 1 analysis, plus one post-Tier 2 follow-up (Investigation 4, 2026-03-06).

---

## Investigation 1: BF16 vs FP16

**Verdict: BF16 ≈ FP16 — no meaningful difference. Use FP16 for Tier 2.**

| Config | FP16 tok/s | BF16 tok/s | Delta |
|--------|-----------|-----------|-------|
| eager b=1 short | 48.2 | 47.6 | -1.2% |
| eager b=4 short | 173.0 | 169.1 | -2.3% |
| eager b=8 short | 320.0 | 311.9 | -2.5% |
| sdpa b=1 short | 50.3 | 50.0 | -0.6% |
| sdpa b=4 short | 192.3 | 188.6 | -1.9% |
| sdpa b=8 short | 363.6 | 356.9 | -1.8% |
| sdpa b=8 medium | 286.8 | 286.0 | -0.3% |
| sdpa b=8 long | 190.1 | 189.1 | -0.5% |

BF16 is consistently 0.3–2.5% slower than FP16. GPU utilization, VRAM footprint, and TTFT are identical. The only difference: BF16 eager long batch=4 OOMs at 10702 MB while FP16 barely squeezed through at 11002 MB. SDPA long batch=8 works identically.

**Run**: `20260221_090517_sweep` — 18 configs (16 success, 2 OOM)

---

## Investigation 2: FP8 High-Batch Saturation

**Verdict: 1189 tok/s at batch=64 but only 62% GPU util — dequant bottleneck is compute-side.**

| Batch | Throughput | GPU% | VRAM Peak | Energy/tok | TTFT |
|-------|-----------|------|-----------|------------|------|
| 8 | 201 tok/s | 37% | 5243 MB | 328 mJ | 137 ms |
| 16 | 396 tok/s | 43% | 5518 MB | 187 mJ | 256 ms |
| 32 | 720 tok/s | 50% | 6070 MB | 124 mJ | 515 ms |
| **48** | **984 tok/s** | **58%** | **6621 MB** | **109 mJ** | **792 ms** |
| **64** | **1189 tok/s** | **62%** | **7182 MB** | **98 mJ** | **1056 ms** |

Throughput continues to scale near-linearly (83% efficiency from b=32→64). GPU utilization climbs slowly from 50%→62% — still far from saturated. VRAM at 7.2 GB leaves headroom for even batch=128 (estimated ~10 GB), though TTFT would exceed 2s.

**98 mJ/token at batch=64** is the most energy-efficient config measured in this project.

This confirms the prediction: HF FP8 dequantizes before every matmul, and no amount of batching will bring utilization above ~70% without native FP8 kernels. **Tier 2 engines should show 2–4x improvement at batch=1.**

**Run**: `20260221_092228_sweep` — 2 configs (2 success)

---

## Investigation 3: torch.compile + Static KV Cache

**Verdict: WORKS. 19–29% speedup over SDPA. 97% GPU utilization. New Tier 1 champion.**

| Config | SDPA tok/s | **Compile+Static** | **vs SDPA** | GPU% |
|--------|-----------|-------------------|-------------|------|
| b=1 short | 50.3 | **64.8** | **+29%** | 97% |
| b=4 short | 192.3 | **239.9** | **+25%** | 97% |
| b=8 short | 363.6 | **431.3** | **+19%** | 97% |
| b=1 medium | 48.9 | **60.1** | **+23%** | 96% |
| b=4 medium | 169.0 | **190.0** | **+12%** | 97% |
| b=8 medium | 286.8 | **290.3** | **+1%** | 98% |

- Compile time: **0.399s** (real compilation, vs 0.007s with dynamic cache)
- GPU utilization: **97–98%** (up from 89–91% with SDPA)
- P50 latency at b=1 short: **1975ms** vs 2544ms SDPA — **22% lower**
- Speedup is highest at low batch + short prompts (29%) and diminishes at high batch + medium (1%)
- **431 tok/s** at FP16 batch=8 short — new absolute FP16 record

The static cache allows torch.compile to actually trace and optimize the generation loop. The inductor backend works correctly on SM-120 with PyTorch 2.11+cu128.

**Run**: `20260221_092653_sweep` — 6 configs (6 success)

---

## Investigation 4: torch.compile + Static KV Cache with FP8

**Date**: 2026-03-06
**Verdict: DOES NOT HELP. Compile+static is slower than both eager and SDPA for FP8.**

Investigation 3 showed compile+static giving +19–29% on FP16. This follow-up tests whether the same optimization benefits FP8.

| Config | Eager tok/s | SDPA tok/s | **Compile+Static** | **vs Eager** | **vs SDPA** | GPU% |
|--------|-----------|-----------|-------------------|-------------|------------|------|
| b=1 short | 24.0 | 25.7 | 24.4 | +1.7% | -5.1% | 33.7% |
| b=4 short | 93.7 | 102.5 | 92.0 | -1.8% | -10.2% | 37.2% |
| b=8 short | 183.2 | 201.4 | 172.1 | **-6.1%** | **-14.5%** | 40.3% |
| b=16 short | 354.6 | 395.6 | 326.0 | **-8.1%** | **-17.6%** | 51.1% |
| b=32 short | 572.7 | 720.1 | 510.1 | **-10.9%** | **-29.2%** | 58.7% |
| b=1 medium | 23.7 | 26.1 | 22.1 | -6.8% | -15.3% | 33.9% |
| b=4 medium | 90.2 | 97.6 | 85.8 | -4.9% | -12.1% | 44.7% |
| b=8 medium | 149.1 | 182.7 | 142.9 | -4.2% | -21.8% | 56.0% |
| b=16 medium | 216.5 | 314.3 | 211.0 | -2.5% | -32.9% | 68.0% |
| b=32 medium | 278.7 | — | OOM (9704 MB) | — | — | — |

- Compile time: **0.006s** (vs 0.399s for FP16) — the compiler is NOT tracing the FP8 model graph
- GPU utilization: **33–68%** — matches eager, far below the 97% achieved by FP16 compile+static
- Latency: b=1 short p50 = 5,251ms (vs 5,331ms eager, 4,979ms SDPA) — marginal improvement over eager, still far worse than SDPA
- VRAM: 5,703–9,704 MB (same trajectory as eager; OOM at b=32 medium like eager)
- Performance **degrades** with increasing batch size — the gap vs SDPA widens from -5% at b=1 to -29% at b=32

**Why it fails**: The FP8 dequantize-before-matmul path in HuggingFace transformers cannot be compiled by torch.compile's inductor backend. The 0.006s compile time (identical to the "zero effect" compile from Tier 1) confirms no real compilation occurs. The static cache helps FP16 because torch.compile can trace the entire generation loop with fixed tensor shapes; for FP8, the `FP8Linear.forward()` dequant operations break the trace.

**Conclusion**: For FP8 on HuggingFace, use SDPA (best) or eager. Compile+static is counterproductive. Native FP8 kernels (vLLM) remain the only path to good FP8 performance.

**Run**: `20260306_050829_sweep` — 10 configs (9 success, 1 OOM)

---

## Updated Tier 1 Leaderboard (All Data)

### Best Throughput

| Rank | Config | tok/s |
|------|--------|-------|
| 1 | FP8 SDPA batch=64 short | **1189** |
| 2 | FP8 SDPA batch=48 short | **984** |
| 3 | FP8 SDPA batch=32 short | 720 |
| 4 | FP8 eager batch=32 short | 573 |
| 5 | FP8 SDPA batch=32 medium | 461 |
| 6 | **FP16 compile+static batch=8 short** | **431** |
| 7 | FP8 SDPA batch=16 short | 396 |
| 8 | FP16 SDPA batch=8 short | 364 |

### Best Latency (batch=1)

| Rank | Config | tok/s | p50 (ms) |
|------|--------|-------|----------|
| 1 | **FP16 compile+static batch=1 short** | **64.8** | **1975** |
| 2 | **FP16 compile+static batch=1 medium** | **60.1** | **2125** |
| 3 | FP16 SDPA batch=1 short | 50.3 | 2544 |
| 4 | BF16 SDPA batch=1 short | 50.0 | 2556 |
| 5 | FP16 SDPA batch=1 medium | 48.9 | 2616 |

### Best Energy Efficiency

| Rank | Config | mJ/token |
|------|--------|----------|
| 1 | FP8 SDPA batch=64 short | **98** |
| 2 | FP8 SDPA batch=48 short | 109 |
| 3 | FP8 SDPA batch=32 short | 124 |
| 4 | FP8 SDPA batch=16 short | 187 |

---

## Tier 2 Decisions

Based on all Tier 1 + 1.5 data:

| Decision | Choice | Reasoning |
|----------|--------|-----------|
| Standard precision | **FP16** | BF16 is 0.3–2.5% slower, same VRAM |
| Include BF16 in Tier 2? | **No** | No benefit over FP16 |
| FP8 batch sizes for Tier 2 | **1, 8, 32, 64** | Test full range; native kernels should fix utilization at all sizes |
| Include torch.compile in comparisons? | **Yes (as Tier 1 champion)** | 431 tok/s is the FP16 bar to beat |
| Priority Tier 2 metric | **FP8 batch=1 throughput** | If vLLM FP8 batch=1 exceeds ~50 tok/s, native kernels are working |
| Key VRAM threshold | **batch=8 long** | HF OOMs; PagedAttention should handle this |

### Expected Tier 2 Targets

| Engine | FP16 b=1 target | FP8 b=1 target | FP8 b=32 target |
|--------|----------------|----------------|-----------------|
| vLLM | >65 tok/s | >80 tok/s | >1500 tok/s |
| SGLang | >65 tok/s | >80 tok/s | >1500 tok/s |
| TRT-LLM | >70 tok/s | >90 tok/s | >2000 tok/s |

These targets assume native FP8 kernels eliminate the dequant bottleneck and bring GPU utilization to >85%.
