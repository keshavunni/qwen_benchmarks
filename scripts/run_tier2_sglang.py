#!/usr/bin/env python3
"""Run Tier 2 SGLang benchmarks.

Setup env (one-time):  bash envs/setup_sglang.sh
Run (option A):        source .venv-sglang/bin/activate && python scripts/run_tier2_sglang.py
Run (option B):        .venv-sglang/bin/python scripts/run_tier2_sglang.py

Usage:
    python scripts/run_tier2_sglang.py                         # all defaults
    python scripts/run_tier2_sglang.py --precision fp16        # single precision
    python scripts/run_tier2_sglang.py --iterations 1 --warmup 0 --batch-sizes 1 --prompt-lengths short --precision fp16  # smoke test
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from qbench.config import (
    TIER2_BATCH_SIZES,
    Backend,
    BenchmarkConfig,
    Precision,
    PromptLength,
)
from qbench.prompts import get_or_create_prompts
from qbench.results import ResultsWriter
from qbench.tier2 import sglang_offline
from qbench.utils.compat import print_system_info
from qbench.utils.model_loader import load_tokenizer


def parse_args():
    p = argparse.ArgumentParser(description="Run Tier 2 SGLang benchmarks")
    p.add_argument(
        "--precision",
        nargs="+",
        default=["fp16", "fp8"],
        help="Precision(s) to benchmark (default: fp16 fp8)",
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
        help="Override batch sizes (default: per-precision Tier 2 list)",
    )
    p.add_argument("--iterations", type=int, default=10, help="Iterations per config")
    p.add_argument("--warmup", type=int, default=5, help="Warmup iterations")
    p.add_argument("--output-tokens", type=int, default=128, help="Tokens to generate")
    p.add_argument("--disable-cuda-graph", action="store_true", default=True,
                   help="Disable CUDA graphs (default: True for SM-120 safety)")
    p.add_argument("--enable-cuda-graph", action="store_true",
                   help="Enable CUDA graphs (opt-in, may crash on SM-120)")
    p.add_argument("--mem-fraction", type=float, default=0.85,
                   help="Static memory fraction (default: 0.85)")
    return p.parse_args()


def main():
    args = parse_args()
    disable_cuda_graph = not args.enable_cuda_graph

    print_system_info()
    print()

    precisions = [Precision(p) for p in args.precision]
    prompt_lengths = [PromptLength(pl) for pl in args.prompt_lengths]

    # Load tokenizer briefly to generate/load prompts and count input tokens
    tokenizer = load_tokenizer("Qwen/Qwen3-4B-Instruct-2507")
    prompts = get_or_create_prompts(tokenizer)

    # Pre-compute input token counts for each prompt length
    input_token_counts = {}
    for pl in prompt_lengths:
        input_token_counts[pl.value] = len(tokenizer.encode(prompts[pl.value]["chat"]))
    del tokenizer

    settings = {
        "engine": "sglang",
        "precisions": [p.value for p in precisions],
        "prompt_lengths": [pl.value for pl in prompt_lengths],
        "batch_sizes": {p.value: (args.batch_sizes or TIER2_BATCH_SIZES.get(p, [1])) for p in precisions},
        "iterations": args.iterations,
        "warmup": args.warmup,
        "output_tokens": args.output_tokens,
        "disable_cuda_graph": disable_cuda_graph,
        "mem_fraction": args.mem_fraction,
    }
    writer = ResultsWriter(tier="tier2", tag="sglang", settings=settings)
    total = 0
    success = 0

    for precision in precisions:
        batch_sizes = args.batch_sizes or TIER2_BATCH_SIZES.get(precision, [1])

        config_for_load = BenchmarkConfig(
            precision=precision,
            backend=Backend.SGLANG,
        )

        print(f"\n{'=' * 70}")
        print(f"Loading: SGLang / {precision.value}")
        print(f"  disable_cuda_graph={disable_cuda_graph}, mem_fraction={args.mem_fraction}")
        print("=" * 70)

        try:
            engine, model_vram = sglang_offline.load(
                config_for_load,
                disable_cuda_graph=disable_cuda_graph,
                mem_fraction=args.mem_fraction,
            )
            print(f"  Model VRAM: {model_vram:.0f} MB")
        except Exception as e:
            print(f"  LOAD FAILED: {e}")
            continue

        for pl in prompt_lengths:
            prompt_data = prompts[pl.value]
            input_tokens = input_token_counts[pl.value]

            for bs in batch_sizes:
                total += 1
                config = BenchmarkConfig(
                    precision=precision,
                    backend=Backend.SGLANG,
                    prompt_length=pl,
                    batch_size=bs,
                    num_iterations=args.iterations,
                    num_warmup=args.warmup,
                    output_tokens=args.output_tokens,
                )

                label = f"  {pl.value:6s} batch={bs:2d}"
                print(f"{label} ... ", end="", flush=True)

                result = sglang_offline.run(
                    config, engine, model_vram,
                    prompt_data["chat"], input_tokens,
                )
                writer.write(result)

                if result.status == "success":
                    success += 1
                    print(
                        f"{result.throughput_tok_s:7.1f} tok/s | "
                        f"p50={result.latency_p50_ms:7.1f}ms | "
                        f"VRAM={result.vram_peak_mb:6.0f}MB | "
                        f"GPU={result.gpu_util_pct:4.0f}% | "
                        f"Power={result.power_avg_watts:5.1f}W"
                    )
                elif result.status == "oom":
                    print(f"OOM at {result.vram_peak_mb:.0f}MB")
                else:
                    print(f"ERROR: {result.error_msg}")

        # Free engine
        engine.shutdown()
        del engine
        gc.collect()
        torch.cuda.empty_cache()

    writer.close()
    print(f"\n{'=' * 70}")
    print(f"Done: {success}/{total} configs succeeded")
    print(f"Results: {writer.path}")


if __name__ == "__main__":
    main()
