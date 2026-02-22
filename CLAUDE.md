# Qwen Benchmarks — Claude Code Context

## Project Purpose
Benchmark inference performance of Qwen/Qwen3-4B-Instruct-2507 on RTX 5070 across multiple software stacks (HuggingFace transformers, vLLM, TensorRT-LLM, SGLang, ExLlamaV2, Triton kernels).

## Hardware
- **GPU**: NVIDIA GeForce RTX 5070 (Blackwell, SM-120)
- **VRAM**: 12 GB GDDR7, 672 GB/s bandwidth
- **FP8 Performance**: 494 TFLOPS (native)
- **Compute Capability**: sm_120

## Environment Requirements
- **CUDA**: 12.8 (required for SM-120)
- **Python**: 3.10
- **PyTorch**: 2.7.0+ with cu128 (nightly index)
- **Package Manager**: uv (all venvs)

## Known SM-120 Compatibility Issues
- FlashAttention-3: NOT supported. Use FA2 community wheels or SDPA fallback.
- vLLM v0.10.0: Broken on SM-120. Use v0.9.2 or v0.13.0+.
- ExLlamaV2: No official Blackwell support. Experimental only.
- torch.compile: May fail with inductor backend on SM-120. Test before relying on it.
- Triton: Requires PyTorch 2.8.0+ for stable SM-120. Nightly builds work.

## VRAM Budget (Qwen3-4B)
- FP16: ~8 GB weights → max batch ~8 (tight)
- FP8: ~4 GB weights → max batch ~32
- INT4: ~2 GB weights → max batch ~64

## Project Structure
- `src/qbench/` — main package (config, runner, metrics, gpu_monitor, per-tier benchmarks)
- `configs/` — TOML benchmark configurations
- `envs/` — per-backend install scripts
- `results/raw/` — JSONL output (git-ignored)
- `results/summaries/` — markdown reports (committed)
- `results/plots/` — PNG visualizations (committed)
- `data/` — prompts and datasets (git-ignored)
- `scripts/` — entry points (smoke_test, run_tier*, compare)

## Virtual Environments
All venvs are created with `uv venv` and deps installed via `uv pip install`.
- `.venv/` — main (Tier 1 + Tier 3), managed by uv
- `.venv-vllm/` — vLLM (separate due to dependency conflicts)
- `.venv-trtllm/` — TensorRT-LLM (Docker fallback: `envs/Dockerfile.trtllm`)
- `.venv-sglang/` — SGLang
- `.venv-exllamav2/` — ExLlamaV2 (experimental)

## Running Benchmarks
Each tier is run independently. Start with smoke test, then tier 1 baselines.
```bash
# Activate main venv
source .venv/bin/activate

# Smoke test
python scripts/smoke_test.py

# Tier 1
python scripts/run_tier1.py

# Tier 2 — setup env once, then run
bash envs/setup_vllm.sh
# Option A: activate and run
source .venv-vllm/bin/activate
python scripts/run_tier2_vllm.py
# Option B: call venv python directly
.venv-vllm/bin/python scripts/run_tier2_vllm.py

# TRT-LLM Docker fallback (if pip install fails)
docker build -t qbench-trtllm -f envs/Dockerfile.trtllm .
docker run --gpus all -v $(pwd)/results:/workspace/results \
    -v $(pwd)/data:/workspace/data \
    qbench-trtllm python scripts/run_tier2_trtllm.py --precision fp16
```

## Key Design Decisions
- OOM is a valid benchmark result (status: "oom"), not an error
- All results stored as JSONL (one BenchmarkResult per line)
- GPU monitoring via pynvml background thread (100ms sampling)
- Identical prompts across all backends for fair comparison
- Warmup: 5 iterations before timing
