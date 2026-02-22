"""Matplotlib visualizations for benchmark results."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd

from .metrics import BenchmarkResult

RESULTS_ROOT = Path(__file__).resolve().parents[2] / "results"

# Consistent color scheme
BACKEND_COLORS = {
    "hf-eager": "#1f77b4",
    "hf-sdpa": "#2ca02c",
    "hf-compile": "#ff7f0e",
    "hf-optimum": "#d62728",
    "vllm": "#9467bd",
    "sglang": "#8c564b",
    "trtllm": "#e377c2",
    "exllamav2": "#7f7f7f",
}

PRECISION_MARKERS = {
    "fp16": "o",
    "fp8": "s",
    "bf16": "^",
    "int4-gptq": "D",
    "int4-awq": "v",
}


def results_to_dataframe(results: list[BenchmarkResult]) -> pd.DataFrame:
    """Convert a list of BenchmarkResults to a pandas DataFrame."""
    rows = [r.to_dict() for r in results]
    df = pd.DataFrame(rows)
    return df


def _save(fig: plt.Figure, name: str, output_dir: Path | None = None) -> Path:
    d = output_dir or (RESULTS_ROOT / "plots")
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_throughput_by_batch(
    df: pd.DataFrame,
    prompt_length: str = "short",
    output_dir: Path | None = None,
) -> Path:
    """Bar chart: throughput vs batch size, grouped by backend+precision."""
    sub = df[(df["status"] == "success") & (df["prompt_length"] == prompt_length)]
    if sub.empty:
        return Path()

    fig, ax = plt.subplots(figsize=(12, 6))

    groups = sub.groupby(["backend", "precision"])
    x_labels = sorted(sub["batch_size"].unique())
    width = 0.8 / max(len(groups), 1)

    for i, ((backend, precision), grp) in enumerate(groups):
        vals = []
        for bs in x_labels:
            row = grp[grp["batch_size"] == bs]
            vals.append(row["throughput_tok_s"].values[0] if len(row) else 0)
        positions = [x + i * width for x in range(len(x_labels))]
        color = BACKEND_COLORS.get(backend, "#333333")
        alpha = 1.0 if precision == "fp16" else 0.7
        ax.bar(positions, vals, width, label=f"{backend} {precision}",
               color=color, alpha=alpha, edgecolor="white", linewidth=0.5)

    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Throughput (tok/s)")
    ax.set_title(f"Throughput by Batch Size — {prompt_length} prompts")
    ax.set_xticks([x + width * len(groups) / 2 for x in range(len(x_labels))])
    ax.set_xticklabels(x_labels)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    return _save(fig, f"throughput_batch_{prompt_length}", output_dir)


def plot_throughput_vs_latency(
    df: pd.DataFrame,
    output_dir: Path | None = None,
) -> Path:
    """Scatter plot: throughput vs p50 latency, colored by backend, shaped by precision."""
    sub = df[df["status"] == "success"]
    if sub.empty:
        return Path()

    fig, ax = plt.subplots(figsize=(10, 7))

    for (backend, precision), grp in sub.groupby(["backend", "precision"]):
        color = BACKEND_COLORS.get(backend, "#333333")
        marker = PRECISION_MARKERS.get(precision, "o")
        ax.scatter(
            grp["latency_p50_ms"],
            grp["throughput_tok_s"],
            c=color,
            marker=marker,
            s=60,
            alpha=0.8,
            label=f"{backend} {precision}",
            edgecolors="white",
            linewidth=0.5,
        )

    ax.set_xlabel("Latency p50 (ms)")
    ax.set_ylabel("Throughput (tok/s)")
    ax.set_title("Throughput vs Latency — All Configs")
    ax.legend(loc="upper right", fontsize=7, ncol=2)
    ax.grid(alpha=0.3)

    return _save(fig, "throughput_vs_latency", output_dir)


def plot_vram_usage(
    df: pd.DataFrame,
    output_dir: Path | None = None,
) -> Path:
    """Bar chart: VRAM peak by config."""
    sub = df[df["status"] == "success"].copy()
    if sub.empty:
        return Path()

    fig, ax = plt.subplots(figsize=(12, 6))

    sub = sub.sort_values(["precision", "backend", "batch_size", "prompt_length"])
    sub["label"] = sub.apply(
        lambda r: f"{r['precision']} {r['backend'].replace('hf-', '')} b{r['batch_size']} {r['prompt_length'][:3]}",
        axis=1,
    )

    colors = [BACKEND_COLORS.get(b, "#333") for b in sub["backend"]]
    ax.barh(range(len(sub)), sub["vram_peak_mb"], color=colors, alpha=0.8)
    ax.set_yticks(range(len(sub)))
    ax.set_yticklabels(sub["label"], fontsize=6)
    ax.set_xlabel("VRAM Peak (MB)")
    ax.set_title("VRAM Usage by Configuration")
    ax.axvline(x=12288, color="red", linestyle="--", alpha=0.5, label="12 GB limit")
    ax.legend()
    ax.grid(axis="x", alpha=0.3)
    ax.invert_yaxis()

    return _save(fig, "vram_usage", output_dir)


def plot_gpu_utilization(
    df: pd.DataFrame,
    output_dir: Path | None = None,
) -> Path:
    """Grouped bar chart: GPU utilization by precision and batch size."""
    sub = df[(df["status"] == "success") & (df["prompt_length"] == "short")].copy()
    if sub.empty:
        return Path()

    # Only show eager and sdpa (compile is same as eager)
    sub = sub[sub["backend"].isin(["hf-eager", "hf-sdpa"])]

    fig, ax = plt.subplots(figsize=(10, 6))

    groups = sub.groupby(["backend", "precision"])
    x_labels = sorted(sub["batch_size"].unique())
    width = 0.8 / max(len(groups), 1)

    for i, ((backend, precision), grp) in enumerate(groups):
        vals = []
        for bs in x_labels:
            row = grp[grp["batch_size"] == bs]
            vals.append(row["gpu_util_pct"].values[0] if len(row) else 0)
        positions = [x + i * width for x in range(len(x_labels))]
        color = BACKEND_COLORS.get(backend, "#333333")
        alpha = 1.0 if precision == "fp16" else 0.7
        ax.bar(positions, vals, width, label=f"{backend} {precision}",
               color=color, alpha=alpha, edgecolor="white", linewidth=0.5)

    ax.set_xlabel("Batch Size")
    ax.set_ylabel("GPU Utilization (%)")
    ax.set_title("GPU Utilization — Short Prompts")
    ax.set_xticks([x + width * len(groups) / 2 for x in range(len(x_labels))])
    ax.set_xticklabels(x_labels)
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    return _save(fig, "gpu_utilization", output_dir)


def plot_energy_efficiency(
    df: pd.DataFrame,
    output_dir: Path | None = None,
) -> Path:
    """Horizontal bar chart: energy per token (mJ) — top 15 most efficient configs."""
    sub = df[(df["status"] == "success") & (df["energy_per_token_mj"] > 0)].copy()
    if sub.empty:
        return Path()

    sub = sub.nsmallest(15, "energy_per_token_mj")
    sub["label"] = sub.apply(
        lambda r: f"{r['precision']} {r['backend'].replace('hf-', '')} b{r['batch_size']} {r['prompt_length'][:3]}",
        axis=1,
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = [BACKEND_COLORS.get(b, "#333") for b in sub["backend"]]
    ax.barh(range(len(sub)), sub["energy_per_token_mj"], color=colors, alpha=0.8)
    ax.set_yticks(range(len(sub)))
    ax.set_yticklabels(sub["label"], fontsize=8)
    ax.set_xlabel("Energy per Token (mJ)")
    ax.set_title("Most Energy-Efficient Configurations (top 15)")
    ax.grid(axis="x", alpha=0.3)
    ax.invert_yaxis()

    return _save(fig, "energy_efficiency", output_dir)


def plot_sdpa_vs_eager(
    df: pd.DataFrame,
    output_dir: Path | None = None,
) -> Path:
    """Paired bar chart comparing SDPA vs eager throughput for matching configs."""
    eager = df[(df["status"] == "success") & (df["backend"] == "hf-eager")]
    sdpa = df[(df["status"] == "success") & (df["backend"] == "hf-sdpa")]
    if eager.empty or sdpa.empty:
        return Path()

    merge_keys = ["precision", "batch_size", "prompt_length"]
    merged = eager.merge(sdpa, on=merge_keys, suffixes=("_eager", "_sdpa"))
    merged["speedup"] = (
        merged["throughput_tok_s_sdpa"] / merged["throughput_tok_s_eager"]
    )
    merged["label"] = merged.apply(
        lambda r: f"{r['precision']} b{r['batch_size']} {r['prompt_length'][:3]}",
        axis=1,
    )

    fig, ax = plt.subplots(figsize=(12, 6))
    x = range(len(merged))
    w = 0.35
    ax.bar([i - w / 2 for i in x], merged["throughput_tok_s_eager"],
           w, label="eager", color=BACKEND_COLORS["hf-eager"])
    ax.bar([i + w / 2 for i in x], merged["throughput_tok_s_sdpa"],
           w, label="sdpa", color=BACKEND_COLORS["hf-sdpa"])

    # Add speedup labels
    for i, row in merged.iterrows():
        idx = list(merged.index).index(i)
        ax.text(
            idx + w / 2,
            row["throughput_tok_s_sdpa"] + 5,
            f"+{(row['speedup'] - 1) * 100:.0f}%",
            ha="center",
            fontsize=7,
            color="green" if row["speedup"] > 1.05 else "gray",
        )

    ax.set_xticks(list(x))
    ax.set_xticklabels(merged["label"], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Throughput (tok/s)")
    ax.set_title("SDPA vs Eager — Throughput Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    return _save(fig, "sdpa_vs_eager", output_dir)


def generate_all_plots(
    results: list[BenchmarkResult],
    output_dir: Path | None = None,
) -> list[Path]:
    """Generate all standard plots from benchmark results."""
    df = results_to_dataframe(results)
    paths = []

    for prompt_len in ["short", "medium", "long"]:
        p = plot_throughput_by_batch(df, prompt_len, output_dir)
        if p != Path():
            paths.append(p)

    for fn in [
        plot_throughput_vs_latency,
        plot_vram_usage,
        plot_gpu_utilization,
        plot_energy_efficiency,
        plot_sdpa_vs_eager,
    ]:
        p = fn(df, output_dir)
        if p != Path():
            paths.append(p)

    return paths
