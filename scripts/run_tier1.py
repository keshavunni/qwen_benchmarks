#!/usr/bin/env python3
"""Run all Tier 1 (HuggingFace) benchmarks.

Usage:
    python scripts/run_tier1.py                       # all defaults
    python scripts/run_tier1.py --precision fp16      # single precision
    python scripts/run_tier1.py --backend hf-eager    # single backend
    python scripts/run_tier1.py --batch-sizes 1 4     # custom batch sizes
    python scripts/run_tier1.py --iterations 5        # quick test
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from qbench.config import (
    BATCH_SIZES,
    Backend,
    BenchmarkConfig,
    Precision,
    PromptLength,
)
from qbench.prompts import get_or_create_prompts
from qbench.results import ResultsWriter
from qbench.tier1 import hf_compile, hf_eager, hf_sdpa
from qbench.utils.compat import print_system_info
from qbench.utils.model_loader import load_tokenizer

BACKENDS = {
    Backend.HF_EAGER: hf_eager,
    Backend.HF_SDPA: hf_sdpa,
    Backend.HF_COMPILE: hf_compile,
}


def parse_args():
    p = argparse.ArgumentParser(description="Run Tier 1 benchmarks")
    p.add_argument(
        "--precision",
        nargs="+",
        default=["fp16", "fp8"],
        help="Precision(s) to benchmark (default: fp16 fp8)",
    )
    p.add_argument(
        "--backend",
        nargs="+",
        default=["hf-eager", "hf-sdpa", "hf-compile"],
        help="Backend(s) to benchmark",
    )
    p.add_argument(
        "--prompt-lengths",
        nargs="+",
        default=["short", "medium", "long"],
        help="Prompt lengths to test",
    )
    p.add_argument(
        "--batch-sizes",
        nargs="+",
        type=int,
        default=None,
        help="Override batch sizes (default: per-precision safe list)",
    )
    p.add_argument("--iterations", type=int, default=20, help="Iterations per config")
    p.add_argument("--warmup", type=int, default=5, help="Warmup iterations")
    p.add_argument("--output-tokens", type=int, default=128, help="Tokens to generate")
    return p.parse_args()


def main():
    args = parse_args()

    print_system_info()
    print()

    precisions = [Precision(p) for p in args.precision]
    backends = [Backend(b) for b in args.backend]
    prompt_lengths = [PromptLength(pl) for pl in args.prompt_lengths]

    # Load tokenizer once to generate prompts
    tokenizer = load_tokenizer("Qwen/Qwen3-4B-Instruct-2507")
    prompts = get_or_create_prompts(tokenizer)
    del tokenizer

    settings = {
        "precisions": [p.value for p in precisions],
        "backends": [b.value for b in backends],
        "prompt_lengths": [pl.value for pl in prompt_lengths],
        "batch_sizes": {p.value: (args.batch_sizes or BATCH_SIZES.get(p, [1])) for p in precisions},
        "iterations": args.iterations,
        "warmup": args.warmup,
        "output_tokens": args.output_tokens,
    }
    writer = ResultsWriter(tier="tier1", tag="sweep", settings=settings)
    total = 0
    success = 0

    for backend_enum in backends:
        module = BACKENDS[backend_enum]

        for precision in precisions:
            batch_sizes = args.batch_sizes or BATCH_SIZES.get(precision, [1])

            # -- load model once per (backend, precision) --
            config_for_load = BenchmarkConfig(
                precision=precision,
                backend=backend_enum,
            )
            print(f"\n{'=' * 70}")
            print(f"Loading: {backend_enum.value} / {precision.value}")
            print("=" * 70)

            try:
                if backend_enum == Backend.HF_COMPILE:
                    model, tok, model_vram, compile_time = module.load(config_for_load)
                    print(f"  Model VRAM: {model_vram:.0f} MB | Compile: {compile_time:.1f}s")
                else:
                    model, tok, model_vram = module.load(config_for_load)
                    compile_time = 0.0
                    print(f"  Model VRAM: {model_vram:.0f} MB")
            except Exception as e:
                print(f"  LOAD FAILED: {e}")
                continue

            # -- iterate over prompt lengths and batch sizes --
            for pl in prompt_lengths:
                prompt_data = prompts[pl.value]

                for bs in batch_sizes:
                    total += 1
                    config = BenchmarkConfig(
                        precision=precision,
                        backend=backend_enum,
                        prompt_length=pl,
                        batch_size=bs,
                        num_iterations=args.iterations,
                        num_warmup=args.warmup,
                        output_tokens=args.output_tokens,
                    )

                    label = f"  {pl.value:6s} batch={bs:2d}"
                    print(f"{label} ... ", end="", flush=True)

                    if backend_enum == Backend.HF_COMPILE:
                        result = module.run(
                            config, model, tok, model_vram,
                            prompt_data["chat"], compile_time,
                        )
                    else:
                        result = module.run(
                            config, model, tok, model_vram,
                            prompt_data["chat"],
                        )

                    writer.write(result)

                    if result.status == "success":
                        success += 1
                        print(
                            f"{result.throughput_tok_s:7.1f} tok/s | "
                            f"p50={result.latency_p50_ms:7.1f}ms | "
                            f"TTFT={result.ttft_ms:6.1f}ms | "
                            f"VRAM={result.vram_peak_mb:6.0f}MB | "
                            f"Power={result.power_avg_watts:5.1f}W"
                        )
                    elif result.status == "oom":
                        print(f"OOM at {result.vram_peak_mb:.0f}MB")
                    else:
                        print(f"ERROR: {result.error_msg}")

            # -- free model --
            del model, tok
            gc.collect()
            torch.cuda.empty_cache()

    writer.close()
    print(f"\n{'=' * 70}")
    print(f"Done: {success}/{total} configs succeeded")
    print(f"Results: {writer.path}")


if __name__ == "__main__":
    main()

  docker run --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 -v $(pwd)/results:/workspace/qbench/results -v $(pwd)/data:/workspace/qbench/data -v ~/.cache/huggingface:/root/.cache/huggingface qbench-trtllm python scripts/run_tier2_trtllm.py --precision fp16 fp8

  This will run the default TIER2_BATCH_SIZES — FP16: [1, 4, 8] and FP8: [1, 8, 32, 64] — across all prompt lengths, which matches your vLLM runs for a direct
  comparison.