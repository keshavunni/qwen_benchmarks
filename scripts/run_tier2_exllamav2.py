#!/usr/bin/env python3
"""Run Tier 2 ExLlamaV2 benchmarks (experimental).

INT4 (GPTQ) only, batch=1 only. No official SM-120 support.
Wrapped in broad try/except — returns status="error" on failure.

Setup env (one-time):  bash envs/setup_exllamav2.sh
Run (option A):        source .venv-exllamav2/bin/activate && python scripts/run_tier2_exllamav2.py
Run (option B):        .venv-exllamav2/bin/python scripts/run_tier2_exllamav2.py

Usage:
    python scripts/run_tier2_exllamav2.py                     # all defaults
    python scripts/run_tier2_exllamav2.py --model-dir /path/to/gptq/model
    python scripts/run_tier2_exllamav2.py --iterations 1 --warmup 0 --prompt-lengths short  # smoke test
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from qbench.config import (
    Backend,
    BenchmarkConfig,
    Precision,
    PromptLength,
)
from qbench.metrics import BenchmarkResult
from qbench.prompts import get_or_create_prompts
from qbench.results import ResultsWriter
from qbench.utils.compat import print_system_info
from qbench.utils.model_loader import load_tokenizer


def parse_args():
    p = argparse.ArgumentParser(description="Run Tier 2 ExLlamaV2 benchmarks (experimental)")
    p.add_argument(
        "--prompt-lengths",
        nargs="+",
        default=["short", "medium", "long"],
        help="Prompt lengths to test",
    )
    p.add_argument("--iterations", type=int, default=10, help="Iterations per config")
    p.add_argument("--warmup", type=int, default=5, help="Warmup iterations")
    p.add_argument("--output-tokens", type=int, default=128, help="Tokens to generate")
    p.add_argument("--model-dir", type=str, default=None,
                   help="Path to GPTQ/EXL2 quantized model directory")
    return p.parse_args()


def main():
    args = parse_args()

    print_system_info()
    print()

    prompt_lengths = [PromptLength(pl) for pl in args.prompt_lengths]

    # Load tokenizer briefly to generate/load prompts and count input tokens
    tokenizer = load_tokenizer("Qwen/Qwen3-4B-Instruct-2507")
    prompts = get_or_create_prompts(tokenizer)

    input_token_counts = {}
    for pl in prompt_lengths:
        input_token_counts[pl.value] = len(tokenizer.encode(prompts[pl.value]["chat"]))
    del tokenizer

    settings = {
        "engine": "exllamav2",
        "precision": "int4-gptq",
        "prompt_lengths": [pl.value for pl in prompt_lengths],
        "batch_sizes": [1],
        "iterations": args.iterations,
        "warmup": args.warmup,
        "output_tokens": args.output_tokens,
        "model_dir": args.model_dir,
    }
    writer = ResultsWriter(tier="tier2", tag="exllamav2", settings=settings)
    total = 0
    success = 0

    # ExLlamaV2: INT4 only, batch=1 only
    precision = Precision.INT4_GPTQ
    config_for_load = BenchmarkConfig(
        precision=precision,
        backend=Backend.EXLLAMAV2,
    )

    print(f"\n{'=' * 70}")
    print(f"Loading: ExLlamaV2 / {precision.value} (experimental)")
    print("=" * 70)

    try:
        from qbench.tier2 import exllamav2_offline

        generator, model_vram = exllamav2_offline.load(
            config_for_load,
            model_dir=args.model_dir,
        )
        print(f"  Model VRAM: {model_vram:.0f} MB")
    except Exception as e:
        print(f"  LOAD FAILED (expected on SM-120): {e}")
        # Write error results for all prompt lengths
        for pl in prompt_lengths:
            total += 1
            result = BenchmarkResult(
                backend=Backend.EXLLAMAV2.value,
                precision=precision.value,
                model_id=config_for_load.get_model_id(),
                batch_size=1,
                prompt_length=pl.value,
                input_tokens=input_token_counts[pl.value],
                output_tokens=args.output_tokens,
                status="error",
                error_msg=f"ExLlamaV2 load failed: {e}",
            )
            writer.write(result)
        writer.close()
        print(f"\nAll configs failed at load. Results: {writer.path}")
        return

    for pl in prompt_lengths:
        prompt_data = prompts[pl.value]
        input_tokens = input_token_counts[pl.value]

        total += 1
        config = BenchmarkConfig(
            precision=precision,
            backend=Backend.EXLLAMAV2,
            prompt_length=pl,
            batch_size=1,
            num_iterations=args.iterations,
            num_warmup=args.warmup,
            output_tokens=args.output_tokens,
        )

        label = f"  {pl.value:6s} batch= 1"
        print(f"{label} ... ", end="", flush=True)

        try:
            result = exllamav2_offline.run(
                config, generator, model_vram,
                prompt_data["chat"], input_tokens,
            )
        except Exception as e:
            result = BenchmarkResult(
                backend=Backend.EXLLAMAV2.value,
                precision=precision.value,
                model_id=config.get_model_id(),
                batch_size=1,
                prompt_length=pl.value,
                input_tokens=input_tokens,
                output_tokens=args.output_tokens,
                status="error",
                error_msg=f"ExLlamaV2 run failed: {e}",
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

    # Free model
    try:
        del generator
    except Exception:
        pass
    gc.collect()
    torch.cuda.empty_cache()

    writer.close()
    print(f"\n{'=' * 70}")
    print(f"Done: {success}/{total} configs succeeded")
    print(f"Results: {writer.path}")


if __name__ == "__main__":
    main()
