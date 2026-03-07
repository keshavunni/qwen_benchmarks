#!/usr/bin/env python3
"""Run Tier 3 cuBLAS GEMM baseline benchmark.

Measures raw FP16 and FP8 matrix multiplication throughput via cuBLAS
at Qwen3-4B's actual weight dimensions. Establishes a roofline reference
for comparing custom Triton kernels.

Usage:
    python scripts/run_tier3_cublas.py                          # full sweep
    python scripts/run_tier3_cublas.py --verify --m-sizes 32    # smoke test
    python scripts/run_tier3_cublas.py --precision fp16         # FP16 only
    python scripts/run_tier3_cublas.py --layers qkv_proj down_proj  # subset
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from qbench.results import ResultsWriter
from qbench.tier3 import (
    M_SIZES,
    QWEN3_4B_GEMM_SHAPES,
    RTX_5070_PEAKS,
    KernelResult,
)
from qbench.tier3.cublas_gemm import run_single, verify_fp8_support
from qbench.utils.compat import print_system_info


def parse_args():
    p = argparse.ArgumentParser(description="Tier 3: cuBLAS GEMM baseline")
    p.add_argument(
        "--precision",
        nargs="+",
        default=["fp16", "fp8"],
        help="Precision(s) to benchmark (default: fp16 fp8)",
    )
    p.add_argument(
        "--m-sizes",
        nargs="+",
        type=int,
        default=None,
        help=f"M dimension sizes (default: {M_SIZES})",
    )
    p.add_argument(
        "--layers",
        nargs="+",
        default=None,
        help=f"Layer names to benchmark (default: all — {list(QWEN3_4B_GEMM_SHAPES)})",
    )
    p.add_argument("--iterations", type=int, default=100, help="Measurement iterations (default: 100)")
    p.add_argument("--warmup", type=int, default=20, help="Warmup iterations (default: 20)")
    p.add_argument("--verify", action="store_true", help="Run FP8 verification before benchmark")
    return p.parse_args()


def _format_result(r: KernelResult) -> str:
    """Format a single result as a compact one-line summary."""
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

    m_sizes = args.m_sizes or M_SIZES
    precisions = args.precision
    layer_names = args.layers or list(QWEN3_4B_GEMM_SHAPES)

    # Validate layer names
    for name in layer_names:
        if name not in QWEN3_4B_GEMM_SHAPES:
            print(f"Unknown layer: {name}")
            print(f"Available: {list(QWEN3_4B_GEMM_SHAPES)}")
            sys.exit(1)

    # FP8 verification
    if args.verify:
        print("Verifying FP8 support...")
        if "fp8" in precisions:
            try:
                ok = verify_fp8_support()
                if ok:
                    print("  FP8 _scaled_mm: PASS (result matches FP16 reference)")
                else:
                    print("  FP8 _scaled_mm: FAIL (result diverges from FP16 reference)")
                    print("  Skipping FP8 benchmarks.")
                    precisions = [p for p in precisions if p != "fp8"]
            except Exception as e:
                print(f"  FP8 _scaled_mm: ERROR ({e})")
                print("  Skipping FP8 benchmarks.")
                precisions = [p for p in precisions if p != "fp8"]
        else:
            print("  Skipped (FP8 not in precision list)")
        print()

    if not precisions:
        print("No precisions to benchmark. Exiting.")
        sys.exit(0)

    # Print plan
    total_runs = len(precisions) * len(layer_names) * len(m_sizes)
    print(f"Benchmark plan: {len(precisions)} precision(s) x {len(layer_names)} layer(s) x {len(m_sizes)} M size(s) = {total_runs} runs")
    print(f"  Precisions: {precisions}")
    print(f"  Layers: {layer_names}")
    print(f"  M sizes: {m_sizes}")
    print(f"  Warmup: {args.warmup} | Iterations: {args.iterations}")
    print(f"  RTX 5070 peaks: FP16={RTX_5070_PEAKS['fp16_tflops']} TFLOPS, FP8={RTX_5070_PEAKS['fp8_tflops']} TFLOPS")
    print()

    settings = {
        "precisions": precisions,
        "layers": layer_names,
        "m_sizes": m_sizes,
        "iterations": args.iterations,
        "warmup": args.warmup,
    }
    writer = ResultsWriter(tier="tier3", tag="cublas_gemm", settings=settings)

    success = 0
    total = 0

    for prec in precisions:
        print(f"{'=' * 78}")
        print(f"  Precision: {prec.upper()}")
        print(f"{'=' * 78}")

        for layer_name in layer_names:
            k, n = QWEN3_4B_GEMM_SHAPES[layer_name]
            print(f"\n  {layer_name} (K={k}, N={n})")
            print(f"  {'-' * 72}")

            for m in m_sizes:
                total += 1
                label = f"    M={m:<5d}"
                print(f"{label} {prec:4s} ... ", end="", flush=True)

                result = run_single(
                    m=m, k=k, n=n,
                    precision=prec,
                    layer_name=layer_name,
                    num_warmup=args.warmup,
                    num_iterations=args.iterations,
                )
                writer.write(result)

                print(_format_result(result))
                if result.status == "success":
                    success += 1

                # Clear CUDA cache between runs
                torch.cuda.empty_cache()

    writer.close()
    print(f"\n{'=' * 78}")
    print(f"Done: {success}/{total} runs succeeded")
    print(f"Results: {writer.path}")


if __name__ == "__main__":
    main()
