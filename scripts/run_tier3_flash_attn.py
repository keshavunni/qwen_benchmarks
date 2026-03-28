#!/usr/bin/env python3
"""Run Tier 3 Triton FlashAttention benchmark.

Benchmarks an optimized Triton FlashAttention-2 kernel against PyTorch SDPA
at Qwen3-4B attention dimensions on the RTX 5070.

Kernel: autoresearch-optimized FA2 (exp2, transposed K, split causal, autotune).

NOTE: Timing uses CPU wall-clock with torch.cuda.synchronize (run_kernel_benchmark)
for consistency with Tier 3 cuBLAS results. The autoresearch development loop used
triton.testing.do_bench (CUDA event timing) which is more accurate for sub-ms kernels.
Consider migrating all Tier 3 benchmarks to CUDA event timing in a future pass.

Usage:
    python scripts/run_tier3_flash_attn.py                  # full sweep
    python scripts/run_tier3_flash_attn.py --verify         # verify + benchmark
    python scripts/run_tier3_flash_attn.py --configs b1_s2048 b8_s2048  # subset
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from qbench.results import ResultsWriter
from qbench.tier3 import KernelResult, RTX_5070_PEAKS, latency_stats_us
from qbench.tier3.triton_flash_attn import (
    ATTENTION_CONFIGS,
    attention_flops,
    flash_attention,
    measure_sdpa,
    run_single,
    verify_kernel,
)
from qbench.utils.compat import print_system_info


def parse_args():
    p = argparse.ArgumentParser(description="Tier 3: Triton FlashAttention benchmark")
    p.add_argument("--verify", action="store_true", help="Run kernel verification before benchmark")
    p.add_argument(
        "--configs",
        nargs="+",
        default=None,
        help=f"Config labels to run (default: all — {[c[5] for c in ATTENTION_CONFIGS]})",
    )
    p.add_argument("--iterations", type=int, default=100, help="Measurement iterations (default: 100)")
    p.add_argument("--warmup", type=int, default=20, help="Warmup iterations (default: 20)")
    p.add_argument("--with-sdpa", action="store_true", help="Also benchmark SDPA for direct comparison")
    return p.parse_args()


def _format_result(r: KernelResult) -> str:
    if r.status == "success":
        return (
            f"{r.tflops:7.1f} TFLOPS ({r.pct_peak:5.1f}% peak) | "
            f"{r.bandwidth_gbs:7.1f} GB/s | "
            f"lat={r.latency_us_p50:7.1f}us"
        )
    elif r.status == "oom":
        return "OOM"
    else:
        return f"ERROR: {r.error_msg}"


def main():
    args = parse_args()

    print_system_info()
    print()

    # Verification
    if args.verify:
        print("Verifying Triton FA kernel against SDPA...")
        try:
            passed, max_err = verify_kernel()
            print(f"  Verification: {'PASS' if passed else 'FAIL'} (max_err={max_err:.6f})")
            if not passed:
                print("  Kernel failed verification. Aborting.")
                sys.exit(1)
        except Exception as e:
            print(f"  Verification: ERROR ({e})")
            sys.exit(1)
        print()

    # Filter configs
    if args.configs:
        valid_labels = {c[5] for c in ATTENTION_CONFIGS}
        for label in args.configs:
            if label not in valid_labels:
                print(f"Unknown config: {label}")
                print(f"Available: {sorted(valid_labels)}")
                sys.exit(1)
        configs = [c for c in ATTENTION_CONFIGS if c[5] in args.configs]
    else:
        configs = ATTENTION_CONFIGS

    # Print plan
    print(f"Benchmark plan: {len(configs)} configs")
    print(f"  Warmup: {args.warmup} | Iterations: {args.iterations}")
    print(f"  RTX 5070 FP16 peak: {RTX_5070_PEAKS['fp16_tflops']} TFLOPS")
    if args.with_sdpa:
        print("  SDPA comparison: enabled")
    print()

    settings = {
        "configs": [c[5] for c in configs],
        "iterations": args.iterations,
        "warmup": args.warmup,
        "with_sdpa": args.with_sdpa,
    }
    writer = ResultsWriter(tier="tier3", tag="triton_flash_attn", settings=settings)

    # SDPA baselines (if requested)
    sdpa_tflops: dict[str, float] = {}
    if args.with_sdpa:
        print("Measuring SDPA baselines...")
        for batch, heads, seq_len, head_dim, causal, label in configs:
            sdpa_lats = measure_sdpa(
                batch, heads, seq_len, head_dim, causal,
                num_warmup=args.warmup, num_iterations=args.iterations,
            )
            median_s = sorted(sdpa_lats)[len(sdpa_lats) // 2]
            flops = attention_flops(batch, heads, seq_len, head_dim, causal)
            sdpa_tflops[label] = flops / (median_s * 1e12) if median_s > 0 else 0.0
            print(f"  {label}: {sdpa_tflops[label]:.1f} TFLOPS (SDPA)")
            torch.cuda.empty_cache()
        print()

    # Benchmark kernel
    success = 0
    total = 0
    current_batch = None

    for batch, heads, seq_len, head_dim, causal, label in configs:
        if batch != current_batch:
            current_batch = batch
            print(f"{'=' * 78}")
            print(f"  batch={batch}")
            print(f"{'=' * 78}")

        total += 1
        print(f"  {label:<15s} ... ", end="", flush=True)

        result = run_single(
            batch=batch,
            num_heads=heads,
            seq_len=seq_len,
            head_dim=head_dim,
            causal=causal,
            label=label,
            num_warmup=args.warmup,
            num_iterations=args.iterations,
        )
        writer.write(result)

        suffix = ""
        if args.with_sdpa and label in sdpa_tflops and result.status == "success":
            ratio = result.tflops / sdpa_tflops[label] if sdpa_tflops[label] > 0 else 0
            suffix = f" | vs SDPA: {ratio:.2f}x"

        print(f"{_format_result(result)}{suffix}")
        if result.status == "success":
            success += 1

        torch.cuda.empty_cache()

    writer.close()
    print(f"\n{'=' * 78}")
    print(f"Done: {success}/{total} runs succeeded")
    print(f"Results: {writer.path}")


if __name__ == "__main__":
    main()
