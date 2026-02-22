#!/usr/bin/env python3
"""Generate plots and summary from benchmark results.

Usage:
    # Generate for the latest tier1 run
    python scripts/generate_report.py

    # Generate for a specific run directory
    python scripts/generate_report.py --run-dir results/tier1/runs/20260215_061225_sweep

    # Generate for a specific JSONL file (plots go alongside it)
    python scripts/generate_report.py --input results/tier1/runs/20260215_061225_sweep/results.jsonl
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qbench.results import load_results, load_all_results, get_latest_run_dir
from qbench.viz import generate_all_plots, results_to_dataframe


def main():
    parser = argparse.ArgumentParser(description="Generate benchmark report and plots")
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to specific JSONL file.",
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        default=None,
        help="Path to a run directory (containing results.jsonl).",
    )
    parser.add_argument(
        "--tier",
        type=str,
        default="tier1",
        help="Tier to generate report for (default: tier1). Used to find latest run.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override output directory for plots. Default: <run_dir>/plots/.",
    )
    args = parser.parse_args()

    # Resolve the run directory and results file
    if args.input:
        input_path = Path(args.input)
        run_dir = input_path.parent
        results = load_results(input_path)
        print(f"Loaded {len(results)} results from {input_path}")
    elif args.run_dir:
        run_dir = Path(args.run_dir)
        jsonl = run_dir / "results.jsonl"
        if not jsonl.exists():
            print(f"ERROR: No results.jsonl found in {run_dir}")
            sys.exit(1)
        results = load_results(jsonl)
        print(f"Loaded {len(results)} results from {jsonl}")
    else:
        run_dir = get_latest_run_dir(args.tier)
        if run_dir is None:
            print(f"ERROR: No runs found for {args.tier}")
            sys.exit(1)
        jsonl = run_dir / "results.jsonl"
        results = load_results(jsonl)
        print(f"Loaded {len(results)} results from latest {args.tier} run: {run_dir.name}")

    # Filter results
    success = [r for r in results if r.status == "success"]
    oom = [r for r in results if r.status == "oom"]
    errors = [r for r in results if r.status == "error"]
    print(f"  Success: {len(success)}, OOM: {len(oom)}, Error: {len(errors)}")

    # Print quick summary
    df = results_to_dataframe(results)
    success_df = df[df["status"] == "success"]
    if not success_df.empty:
        print("\n--- Quick Summary ---")
        print(f"Best throughput: {success_df['throughput_tok_s'].max():.1f} tok/s")
        best_row = success_df.loc[success_df["throughput_tok_s"].idxmax()]
        print(f"  Config: {best_row['backend']} {best_row['precision']} "
              f"batch={best_row['batch_size']} {best_row['prompt_length']}")

        b1 = success_df[success_df["batch_size"] == 1]
        if not b1.empty:
            best_b1 = b1.loc[b1["throughput_tok_s"].idxmax()]
            print(f"Best batch=1 throughput: {best_b1['throughput_tok_s']:.1f} tok/s "
                  f"({best_b1['backend']} {best_b1['precision']} {best_b1['prompt_length']})")

        print(f"Lowest TTFT: {success_df['ttft_ms'].min():.1f} ms")
        best_ttft = success_df.loc[success_df["ttft_ms"].idxmin()]
        print(f"  Config: {best_ttft['backend']} {best_ttft['precision']} "
              f"batch={best_ttft['batch_size']} {best_ttft['prompt_length']}")

    # Generate plots into run_dir/plots/ (or override)
    plots_dir = Path(args.output_dir) if args.output_dir else (run_dir / "plots")
    print(f"\n--- Generating Plots ---")
    paths = generate_all_plots(results, plots_dir)
    for p in paths:
        print(f"  Saved: {p}")

    print(f"\nDone! Generated {len(paths)} plots in {plots_dir}")


if __name__ == "__main__":
    main()
