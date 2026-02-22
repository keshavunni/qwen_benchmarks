# Qwen3-4B Inference Benchmarking Plan

Benchmark Qwen/Qwen3-4B-Instruct-2507 inference on RTX 5070 (12GB, SM-120 Blackwell) across multiple software stacks and precision formats.

## Model Variants

| Variant | Precision | Weight Size | Source |
|---------|-----------|-------------|--------|
| Qwen/Qwen3-4B-Instruct-2507 | FP16/BF16 | ~8 GB | HuggingFace |
| Qwen/Qwen3-4B-Instruct-2507-FP8 | FP8 (E4M3) | ~4 GB | HuggingFace (official) |
| INT4-GPTQ | INT4 | ~2 GB | auto-gptq quantized |
| INT4-AWQ | INT4 | ~2 GB | autoawq quantized |

## Benchmark Tiers

### Tier 0: Smoke Test
Validate each backend loads the model and generates correct output before benchmarking.

### Tier 1: HuggingFace Baselines
| ID | Backend | Precisions | Notes |
|----|---------|-----------|-------|
| 1a | transformers (eager) | FP16, FP8, INT4-GPTQ, INT4-AWQ | Ground truth baseline |
| 1b | transformers + torch.compile | FP16, FP8 | May fail on SM-120 |
| 1c | transformers + SDPA | FP16, FP8 | Replaces deprecated BetterTransformer |
| 1d | optimum (ONNX Runtime) | FP16 | If Qwen3 arch supported |

### Tier 2: Optimized Inference Engines
| ID | Backend | Precisions | Notes |
|----|---------|-----------|-------|
| 2a | vLLM | FP16, FP8, AWQ, GPTQ | Online + offline + continuous batching |
| 2b | TensorRT-LLM | FP16, FP8, FP4 | FP4 is Blackwell-unique |
| 2c | SGLang | FP16, FP8, AWQ | Feb 2026 Blackwell release |
| 2d | ExLlamaV2 | INT4 | Experimental, no official SM-120 support |

### Tier 3: Custom Kernels
| ID | Backend | Notes |
|----|---------|-------|
| 3a | SageAttention 2.2.0 | Blackwell-native quantized attention |
| 3b | Triton FlashAttention | Custom Triton attention kernel |
| 3c | Triton FP8 matmul | Custom FP8 GEMM kernel |
| 3d | cuBLAS baseline | FP16 vs FP8 reference GEMM |

## Metrics

| Metric | Unit | Description |
|--------|------|-------------|
| throughput | tokens/sec | Output tokens / wall time |
| latency_p50 | ms | Median per-token latency |
| latency_p95 | ms | 95th percentile per-token latency |
| ttft | ms | Time to first token |
| vram_peak | MB | Peak GPU memory usage |
| vram_model | MB | Model weights memory |
| gpu_util_pct | % | SM utilization (pynvml, 100ms sampling) |
| power_avg_watts | W | Average power draw |
| energy_per_token_mj | mJ | Energy per output token |
| compilation_time | sec | torch.compile overhead (Tier 1b only) |
| batch_throughput | req/sec | Requests per second |

## Test Scenarios

### 1. Single Request (latency-focused)
- Input: 512 tokens → Generate: 128 tokens
- Measure TTFT and per-token latency

### 2. Batch Sweep (throughput-focused)
Batch sizes are **precision-dependent** due to 12GB VRAM:

| Precision | Batch Sizes |
|-----------|-------------|
| FP16 | 1, 4, 8 |
| FP8 | 1, 4, 8, 16, 32 |
| INT4 | 1, 4, 8, 16, 32, 64 |

### 3. Continuous Batching (vLLM, SGLang only)
- Simulated request stream with Poisson arrival
- Measure throughput under concurrent load

### 4. Decode-Only (pure overhead test)
- Input: 10 tokens → Generate: 1 token
- Measures framework overhead

## Prompts

**Prompt lengths:** short (~100 tok), medium (~500 tok), long (~1500 tok)

**Phase 1 — Synthetic** (deterministic, reproducible):
```python
base = "The quick brown fox jumps over the lazy dog. " * (target_tokens // 10)
```
Saved to `data/synthetic/` for exact reproducibility.

**Phase 2 — Real-world:**
Dataset: `anon8231489123/ShareGPT_Vicuna_unfiltered`

## VRAM & OOM Strategy

OOM is treated as a **valid benchmark result** (`status: "oom"`), not an error. The runner catches `torch.cuda.OutOfMemoryError`, records the VRAM snapshot, calls `torch.cuda.empty_cache()`, and continues.

| Precision | Weights | Batch 1 | Batch 8 | Batch 16 | Batch 32 |
|-----------|---------|---------|---------|----------|----------|
| FP16 | ~8 GB | OK | Tight | OOM likely | OOM |
| FP8 | ~4 GB | OK | OK | OK | Tight |
| INT4 | ~2 GB | OK | OK | OK | OK |

## Environment Isolation

Separate venvs per Tier 2 backend (dependency conflicts):
- `.venv/` — Main: Tier 1 + Tier 3 (uv-managed)
- `.venv-vllm/` — vLLM (v0.9.2 or v0.13.0+)
- `.venv-trtllm/` — TensorRT-LLM
- `.venv-sglang/` — SGLang
- `.venv-exllamav2/` — ExLlamaV2 (experimental)

Setup scripts in `envs/` directory.

## Execution Order

1. **Project setup** — repo structure, deps, prompts
2. **Smoke tests** — verify every backend loads and generates
3. **Tier 1** — HF baselines (eager → compile → SDPA → Optimum)
4. **Tier 2** — vLLM → SGLang → TRT-LLM → ExLlamaV2
5. **Tier 3** — SageAttention → Triton kernels → cuBLAS
6. **Analysis** — cross-tier comparison, reports, plots

## Known Risks

| Risk | Mitigation |
|------|------------|
| torch.compile fails on SM-120 | Record as "unsupported", skip |
| vLLM version mismatch | Pin v0.9.2 or v0.13.0+, smoke test first |
| TRT-LLM engine build OOMs | Build with `--max_batch_size 1`, CPU offload |
| ExLlamaV2 no SM-120 support | Budget 1 hour, document failure, move on |
| FA2 community wheels broken | Fall back to SDPA (always works) |
| FP16 batch 16+ OOMs | Expected — FP8/INT4 are practical for 12GB |

## Results Format

- **Raw**: JSONL files in `results/raw/` (git-ignored)
- **Summaries**: Markdown reports in `results/summaries/` (committed)
- **Plots**: PNG visualizations in `results/plots/` (committed)

Each JSONL line is a self-contained `BenchmarkResult` with full config, metrics, GPU info, and timestamp.
