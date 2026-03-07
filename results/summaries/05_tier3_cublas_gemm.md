# Tier 3 Benchmark Summary — cuBLAS GEMM Baseline on RTX 5070

**Date**: 2026-03-05
**GPU**: NVIDIA GeForce RTX 5070 (12 GB GDDR7, SM-120 Blackwell)
**Driver**: 575.57.08 | **CUDA**: 12.8 | **PyTorch**: 2.11.0.dev20260213+cu128
**Iterations**: 100 per config (20 warmup)
**Model dimensions**: Qwen3-4B-Instruct-2507 linear layers

**Theoretical peaks**: FP16 = 247 TFLOPS | FP8 = 494 TFLOPS | Memory BW = 672 GB/s

---

## Key Findings

### 1. FP16 cuBLAS saturates at ~66 TFLOPS (26.8% of peak)
All four layer shapes converge to 62–66 TFLOPS at large M (≥512). This is the practical roofline for FP16 matmul on the RTX 5070 via cuBLAS. The gap to the 247 TFLOPS theoretical peak is expected — theoretical peak assumes fully pipelined FMA across all SMs, while cuBLAS HGEMM includes memory staging, tile overhead, and occupancy limits.

### 2. FP8 cuBLAS reaches ~127 TFLOPS (25.6% of peak) — 1.9x over FP16
At M=2048, FP8 consistently delivers ~1.9x the TFLOPS of FP16 across all layer shapes. This is close to the expected 2x from halving the element size, confirming FP8 compute is functional on SM-120.

### 3. FP8 is slower than FP16 at small M (decode regime)
At M≤32, FP8 is **slower** than FP16 in absolute latency. For example at qkv_proj M=32: FP16 = 31.2μs vs FP8 = 61.6μs. The row-wise scaling overhead in `_scaled_mm_v2` and less-optimized cuBLAS FP8 kernel selection for small tiles dominate at low M.

### 4. SM-120 requires `_scaled_mm_v2` (not `_scaled_mm`) for FP8
The standard `torch._scaled_mm` API fails with `CUBLAS_STATUS_NOT_SUPPORTED` on Blackwell. FP8 GEMM works via `torch.ops.aten._scaled_mm_v2` with recipe=1 (row-wise scaling) and column-major B layout. This is a PyTorch nightly / CUDA 12.8 limitation that may improve with CUDA 12.9+.

### 5. Memory bandwidth peaks at small M (bandwidth-bound regime)
At M=1–8, bandwidth reaches 541–920 GB/s for FP16, exceeding the 672 GB/s DRAM spec. This indicates L2 cache hits when weight matrices fit in cache. FP8 bandwidth is lower (154–364 GB/s) due to kernel overhead at these tiny sizes.

### 6. gate_up_proj is the dominant cost per layer
At M=2048 FP16, gate_up_proj takes 2870μs vs 523μs for qkv_proj (5.5x). The (2560 × 17920) shape is 5.6x more FLOPs, so the compute scaling is nearly linear — good news for kernel optimization targeting this shape.

---

## FP16 TFLOPS by Layer and M

| M    | qkv_proj (2560×3200) | o_proj (2560×2560) | gate_up_proj (2560×17920) | down_proj (8960×2560) |
|------|---------------------:|-------------------:|--------------------------:|----------------------:|
| 1    |          0.4 ( 0.1%) |        0.4 ( 0.2%) |               0.5 ( 0.2%) |           0.6 ( 0.2%) |
| 8    |          3.2 ( 1.3%) |        5.0 ( 2.0%) |               4.4 ( 1.8%) |           7.3 ( 3.0%) |
| 32   |         16.8 ( 6.8%) |       16.8 ( 6.8%) |              16.0 ( 6.5%) |          24.0 ( 9.7%) |
| 128  |         39.4 (15.9%) |       30.4 (12.3%) |              57.8 (23.4%) |          57.2 (23.2%) |
| 256  |         54.7 (22.1%) |       46.7 (18.9%) |              63.5 (25.7%) |          62.8 (25.4%) |
| 512  |         58.8 (23.8%) |       58.8 (23.8%) |              65.5 (26.5%) |          62.0 (25.1%) |
| 1024 |         58.4 (23.6%) |       62.1 (25.1%) |              66.2 (26.8%) |          65.6 (26.6%) |
| 2048 |         64.2 (26.0%) |       65.2 (26.4%) |              65.5 (26.5%) |          65.9 (26.7%) |

## FP8 TFLOPS by Layer and M

| M    | qkv_proj (2560×3200) | o_proj (2560×2560) | gate_up_proj (2560×17920) | down_proj (8960×2560) |
|------|---------------------:|-------------------:|--------------------------:|----------------------:|
| 1    |          0.3 ( 0.1%) |        0.3 ( 0.1%) |               0.7 ( 0.1%) |           0.5 ( 0.1%) |
| 8    |          3.0 ( 0.6%) |        2.1 ( 0.4%) |               4.5 ( 0.9%) |           4.2 ( 0.8%) |
| 32   |          8.5 ( 1.7%) |       10.3 ( 2.1%) |              23.6 ( 4.8%) |          18.5 ( 3.7%) |
| 128  |         34.4 ( 7.0%) |       41.4 ( 8.4%) |              70.7 (14.3%) |          43.1 ( 8.7%) |
| 256  |         47.9 ( 9.7%) |       66.8 (13.5%) |             112.3 (22.7%) |          73.7 (14.9%) |
| 512  |         76.2 (15.4%) |       79.0 (16.0%) |             122.8 (24.9%) |         102.3 (20.7%) |
| 1024 |         82.5 (16.7%) |       85.1 (17.2%) |             124.5 (25.2%) |         109.9 (22.2%) |
| 2048 |        111.1 (22.5%) |      115.7 (23.4%) |             126.6 (25.6%) |         126.1 (25.5%) |

---

## Latency (μs, p50)

### FP16

| M    | qkv_proj | o_proj | gate_up_proj | down_proj |
|------|----------|--------|--------------|-----------|
| 1    |     44.4 |   34.5 |        169.4 |      77.2 |
| 8    |     40.4 |   20.8 |        166.8 |      50.0 |
| 32   |     31.2 |   25.0 |        184.0 |      61.2 |
| 128  |     53.2 |   55.2 |        203.1 |     102.6 |
| 256  |     76.7 |   71.8 |        370.0 |     187.1 |
| 512  |    142.6 |  114.1 |        717.3 |     379.1 |
| 1024 |    287.4 |  216.2 |       1418.2 |     716.1 |
| 2048 |    522.7 |  411.8 |       2869.8 |    1426.0 |

### FP8

| M    | qkv_proj | o_proj | gate_up_proj | down_proj |
|------|----------|--------|--------------|-----------|
| 1    |     53.2 |   45.2 |        126.1 |      86.7 |
| 8    |     44.1 |   48.8 |        162.1 |      88.3 |
| 32   |     61.6 |   40.6 |        124.6 |      79.3 |
| 128  |     61.0 |   40.6 |        166.1 |     136.2 |
| 256  |     87.6 |   50.2 |        209.1 |     159.3 |
| 512  |    110.2 |   85.0 |        382.7 |     229.6 |
| 1024 |    203.5 |  157.7 |        754.7 |     427.5 |
| 2048 |    302.0 |  232.0 |       1484.2 |     745.3 |

---

## FP8 vs FP16 Speedup (latency ratio)

| M    | qkv_proj | o_proj | gate_up_proj | down_proj |
|------|----------|--------|--------------|-----------|
| 1    |   0.84x  | 0.76x  |      1.34x   |    0.89x  |
| 8    |   0.92x  | 0.43x  |      1.03x   |    0.57x  |
| 32   |   0.51x  | 0.62x  |      1.48x   |    0.77x  |
| 128  |   0.87x  | 1.36x  |      1.22x   |    0.75x  |
| 256  |   0.88x  | 1.43x  |      1.77x   |    1.17x  |
| 512  |   1.29x  | 1.34x  |      1.88x   |    1.65x  |
| 1024 |   1.41x  | 1.37x  |      1.88x   |    1.68x  |
| 2048 |   1.73x  | 1.77x  |      1.93x   |    1.91x  |

FP8 only outperforms FP16 when M ≥ 256–512 (prefill-scale batch sizes). For autoregressive decode (M=1–32), FP16 is faster.

---

## Bandwidth (GB/s, p50)

### FP16

| M    | qkv_proj | o_proj | gate_up_proj | down_proj |
|------|----------|--------|--------------|-----------|
| 1    |    368.9 |  379.7 |        541.8 |     594.3 |
| 8    |    408.2 |  633.8 |        552.2 |     920.3 |
| 32   |    536.4 |  537.5 |        505.7 |     762.2 |
| 128  |    335.4 |  261.1 |        477.6 |     475.9 |
| 256  |    251.9 |  219.0 |        276.3 |     276.6 |
| 512  |    156.2 |  160.8 |        157.2 |     152.1 |
| 1024 |     98.0 |  109.1 |         94.3 |      97.0 |
| 2048 |     76.5 |   82.8 |         61.2 |      65.3 |

At M=8 down_proj: 920 GB/s exceeds 672 GB/s DRAM spec → L2 cache effect.

---

## Roofline Context

The cuBLAS GEMM results establish a practical roofline for the RTX 5070:

| Metric                        | FP16      | FP8        |
|-------------------------------|-----------|------------|
| Theoretical peak              | 247 TFLOPS | 494 TFLOPS |
| Measured cuBLAS peak          | 66.2 TFLOPS | 126.6 TFLOPS |
| Achieved % of theoretical     | 26.8%     | 25.6%      |
| Best layer shape              | gate_up_proj M=1024 | gate_up_proj M=2048 |
| Crossover M (FP8 > FP16)     | —         | ~256–512   |

Any custom Triton kernel achieving >66 TFLOPS (FP16) or >127 TFLOPS (FP8) at these dimensions would exceed the cuBLAS baseline.

---

## Comparison with Tier 1

Tier 1 (HuggingFace) showed FP8 at only 33–60% GPU utilization. The cuBLAS baseline helps explain why:

- **cuBLAS FP8 at M=1 (decode)**: 0.3–0.7 TFLOPS — kernel launch overhead dominates
- **cuBLAS FP8 at M=128**: 34–71 TFLOPS — this is the per-layer throughput during a batch=1 prefill
- **HF FP8 adds dequantize overhead** on top of already-slow small-M FP8 GEMM

The real opportunity for FP8 is prefill (large M) and batched decode (M = batch_size × num_heads). For single-token decode, FP16 cuBLAS is actually faster.

---

## Recommendations for Custom Kernels (Tier 3 continued)

1. **Target gate_up_proj (2560×17920)** first — largest FLOP count per layer, most room for improvement
2. **FP16 is the better baseline for decode** — don't bother with FP8 at M<128
3. **Fused gate+up+SiLU kernel** could beat cuBLAS by avoiding the intermediate write of the full (M×17920) output
4. **Block-scaled FP8** (MX formats on Blackwell) may improve small-M FP8 when cuBLAS/CUDA support matures
5. **Consider BF16** — not tested here, but cuBLAS BF16 GEMM may have different performance characteristics on SM-120
