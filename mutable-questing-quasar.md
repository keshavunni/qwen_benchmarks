# Plan: Qwen3-4B Inference Benchmarking Project Setup

## Context

Setting up a fresh benchmarking project to measure RTX 5070 (12GB GDDR7, SM-120 Blackwell) inference performance using Qwen/Qwen3-4B-Instruct-2507 across multiple software stacks. The GPU has native FP8 support (494 TFLOPS) but limited VRAM and incomplete software ecosystem support for the Blackwell architecture.

Key hardware constraints discovered:
- CUDA 12.8 required, PyTorch 2.7.0+ with cu128
- FlashAttention-3 does NOT support SM-120; FA2 needs community wheels
- vLLM v0.10.0 broken on Blackwell; use v0.9.2 or v0.13.0+
- ExLlamaV2 has no official Blackwell support
- FP16 model (~8GB weights) leaves little room for KV cache at higher batch sizes

## Improvements Over Original Proposal

1. **FP8 as first-class benchmark** — RTX 5070's strongest precision format (494 TFLOPS). Official FP8 model variant exists.
2. **Quantization matrix** — Add INT4-GPTQ, INT4-AWQ, and FP4 (TRT-LLM only) across applicable tiers
3. **SageAttention** replaces FA3 as the Blackwell-native attention benchmark
4. **Batch sizes are precision-dependent** — FP16 caps at batch 8, FP8 at 32, INT4 at 64
5. **Additional metrics** — GPU utilization %, power draw (watts), energy-per-token (mJ)
6. **Correctness validation** — verify output quality against a reference for every backend
7. **BetterTransformer is deprecated** — replaced by SDPA (torch scaled_dot_product_attention) in modern transformers. We'll benchmark SDPA instead.

## Revised Tier Structure

### Tier 0: Smoke Test
Validate each backend loads the model and produces correct output before benchmarking.

### Tier 1: HuggingFace Baselines
- **1a**: transformers eager (FP16, FP8, INT4-GPTQ, INT4-AWQ)
- **1b**: transformers + torch.compile (FP16, FP8) — may fail on SM-120
- **1c**: transformers + SDPA (replaces BetterTransformer)
- **1d**: optimum (ONNX Runtime)

### Tier 2: Optimized Inference Engines
- **2a**: vLLM (FP16, FP8, AWQ, GPTQ) — online + offline + continuous batching
- **2b**: TensorRT-LLM (FP16, FP8, FP4) — FP4 is Blackwell-unique
- **2c**: SGLang (FP16, FP8, AWQ)
- **2d**: ExLlamaV2 (INT4) — experimental, may not work on SM-120

### Tier 3: Custom Kernels
- **3a**: SageAttention 2.2.0 (Blackwell-native attention)
- **3b**: Triton FlashAttention kernel
- **3c**: Triton FP8 matmul kernel
- **3d**: cuBLAS baseline (FP16 vs FP8 GEMM)

## VRAM & Batch Size Matrix

| Precision | Weights | Batch Sizes | Max Safe Batch |
|-----------|---------|-------------|----------------|
| FP16      | ~8 GB   | 1, 4, 8     | 8 (maybe 16 short prompts) |
| FP8       | ~4 GB   | 1, 4, 8, 16, 32 | 32 |
| INT4      | ~2 GB   | 1, 4, 8, 16, 32, 64 | 64 |

OOM is treated as a valid result — runner catches it and records `status: "oom"`.

## Metrics

```
throughput          tokens/sec (output tokens / wall time)
latency_p50         ms
latency_p95         ms
ttft                ms (time to first token)
vram_peak           MB
vram_model          MB (weights only)
gpu_util_pct        % SM utilization (via pynvml, sampled every 100ms)
power_avg_watts     W average power draw
energy_per_token_mj mJ per output token
compilation_time    sec (torch.compile only)
batch_throughput    requests/sec
```

## Test Scenarios

1. **Single request** — 512 input → 128 output tokens (latency-focused)
2. **Batch sweep** — batch 1,4,8,16,32 (precision-dependent caps above)
3. **Continuous batching** — simulated request stream (vLLM, SGLang only)
4. **Decode-only** — 10 input → 1 output token (pure latency/overhead test)

Prompts: short (~100 tok), medium (~500 tok), long (~1500 tok)
- Synthetic first (deterministic, saved to `data/synthetic/`)
- Then ShareGPT (`anon8231489123/ShareGPT_Vicuna_unfiltered`)

## Repo Structure

```
qwen_benchmarks/
├── pyproject.toml                  # uv project, core deps
├── .python-version                 # 3.10
├── CLAUDE.md                       # Project context for Claude Code
├── PLAN.md                         # This plan (copy of key details)
├── .gitignore
│
├── src/
│   └── qbench/                     # Main package
│       ├── __init__.py
│       ├── config.py               # Pydantic benchmark config models
│       ├── runner.py               # Core runner (warmup, timing, OOM handling)
│       ├── metrics.py              # BenchmarkResult dataclass, metric computation
│       ├── gpu_monitor.py          # Background pynvml thread (power, util, VRAM)
│       ├── prompts.py              # Prompt generation & loading
│       ├── results.py              # JSONL I/O
│       ├── validation.py           # Output correctness checks
│       ├── report.py               # Markdown report generation
│       ├── viz.py                  # Matplotlib plots
│       │
│       ├── tier1/                  # HuggingFace baselines
│       │   ├── __init__.py
│       │   ├── hf_eager.py
│       │   ├── hf_compile.py
│       │   ├── hf_sdpa.py
│       │   └── hf_optimum.py
│       │
│       ├── tier2/                  # Optimized engines
│       │   ├── __init__.py
│       │   ├── vllm_bench.py
│       │   ├── trtllm_bench.py
│       │   ├── sglang_bench.py
│       │   └── exllamav2_bench.py
│       │
│       ├── tier3/                  # Custom kernels
│       │   ├── __init__.py
│       │   ├── sage_attention.py
│       │   ├── triton_attention.py
│       │   ├── triton_fp8_matmul.py
│       │   └── cublas_baseline.py
│       │
│       └── utils/
│           ├── __init__.py
│           ├── model_loader.py     # Unified model loading (all precisions)
│           ├── vram.py             # VRAM tracking helpers
│           └── compat.py           # SM-120 compatibility checks
│
├── configs/
│   ├── default.toml                # Default benchmark config
│   └── scenarios/
│       ├── single_request.toml
│       ├── batch_sweep.toml
│       └── continuous_batch.toml
│
├── envs/                           # Per-backend install scripts
│   ├── base.sh
│   ├── tier1.sh
│   ├── tier2_vllm.sh
│   ├── tier2_trtllm.sh
│   ├── tier2_sglang.sh
│   ├── tier2_exllamav2.sh
│   └── tier3.sh
│
├── results/                        # Benchmark outputs
│   ├── raw/                        # JSONL per run (git-ignored)
│   ├── summaries/                  # Markdown reports (committed)
│   └── plots/                      # PNG visualizations (committed)
│
├── data/                           # Prompts & datasets (git-ignored)
│   ├── synthetic/
│   └── sharegpt/
│
├── scripts/
│   ├── smoke_test.py               # Validate all backends work
│   ├── run_tier1.py
│   ├── run_tier2_vllm.py
│   ├── run_all.py
│   └── compare.py                  # Cross-run comparison
│
└── tests/
    ├── test_metrics.py
    ├── test_runner.py
    └── test_results.py
```

## Environment Isolation Strategy

Tier 2 backends have **conflicting dependencies** — separate venvs per backend:

```
.venv/              # Main: Tier 1 + Tier 3 (uv-managed)
.venv-vllm/         # vLLM
.venv-trtllm/       # TensorRT-LLM
.venv-sglang/       # SGLang
.venv-exllamav2/    # ExLlamaV2 (experimental)
```

All venvs git-ignored. `envs/*.sh` scripts create and populate each one.

## Implementation Steps

### Step 1: Initialize repo structure
- `git init`, create directory tree, `.gitignore`, `.python-version`
- Create `pyproject.toml` with uv config and pytorch-nightly index
- Create `CLAUDE.md` with hardware specs, env details, known issues
- Create `PLAN.md` (condensed version of this plan)

### Step 2: Core infrastructure
- `config.py` — Pydantic models for BenchmarkConfig
- `metrics.py` — BenchmarkResult dataclass
- `gpu_monitor.py` — pynvml background monitoring thread
- `runner.py` — warmup, timing loop, OOM handling
- `results.py` — JSONL read/write
- `prompts.py` — synthetic prompt generation

### Step 3: Tier 1 benchmarks (one at a time)
- Start with `hf_eager.py` (FP16 baseline) — ground truth
- Then FP8, INT4-GPTQ, INT4-AWQ variants
- Then torch.compile, SDPA, Optimum
- Generate tier1 summary report

### Step 4: Tier 2 benchmarks (one at a time)
- vLLM first (most reliable, most important)
- Then SGLang, TensorRT-LLM, ExLlamaV2
- Each gets its own venv setup via `envs/` script

### Step 5: Tier 3 benchmarks
- SageAttention, Triton kernels, cuBLAS baselines

### Step 6: Cross-tier comparison
- `compare.py` — generates final reports, plots, analysis

## Known Risks

| Risk | Impact | Mitigation |
|------|--------|------------|
| torch.compile fails on SM-120 | Skip Tier 1b | Record as "unsupported", compare with/without |
| vLLM version incompatibility | Blocks Tier 2a | Pin v0.9.2 or v0.13.0+, test in smoke test first |
| TRT-LLM engine build OOMs | Can't build engine | Build with `--max_batch_size 1`, use CPU offload |
| ExLlamaV2 SM-120 unsupported | Skip Tier 2d | Budget 1 hour, document failure, move on |
| FA2 community wheels broken | No FlashAttention | Fall back to SDPA (always works) |
| FP16 batch 16+ OOMs | Limited FP16 testing | Expected — FP8/INT4 are the practical formats for 12GB |

## Verification

After implementation of each tier:
1. Run `smoke_test.py` to verify backends load and generate
2. Run single-request benchmark (batch=1, medium prompt) as sanity check
3. Verify JSONL output is parseable and metrics are reasonable
4. Generate summary report and visually inspect plots
5. Compare throughput numbers against published benchmarks for sanity
