"""Tier 3: Custom kernel benchmarks — shared dataclass and utilities."""

from __future__ import annotations

import statistics
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Callable

import torch

from ..gpu_monitor import GPUMonitor

# ---------------------------------------------------------------------------
# Qwen3-4B actual layer GEMM dimensions: (K, N)
# K = input features, N = output features
# ---------------------------------------------------------------------------
QWEN3_4B_GEMM_SHAPES: dict[str, tuple[int, int]] = {
    "qkv_proj": (2560, 3200),      # q(2560)+k(320)+v(320) packed
    "o_proj": (2560, 2560),         # attention output
    "gate_up_proj": (2560, 17920),  # gate(8960)+up(8960) packed
    "down_proj": (8960, 2560),      # MLP down projection
}

# M dimension sweep: decode (M=1) through prefill (M=2048)
M_SIZES = [1, 8, 32, 128, 256, 512, 1024, 2048]

# RTX 5070 theoretical peaks
RTX_5070_PEAKS = {
    "fp16_tflops": 247.0,
    "fp8_tflops": 494.0,
    "memory_bw_gbs": 672.0,
}

# Element size in bytes per precision
_ELEM_BYTES = {"fp16": 2, "fp8": 1}


@dataclass
class KernelResult:
    """Result from a single kernel benchmark run."""

    # --- config ---
    backend: str = ""
    kernel: str = ""
    precision: str = ""
    layer_name: str = ""
    m: int = 0
    k: int = 0
    n: int = 0

    # --- performance ---
    tflops: float = 0.0
    pct_peak: float = 0.0
    bandwidth_gbs: float = 0.0
    arithmetic_intensity: float = 0.0
    latency_us_mean: float = 0.0
    latency_us_p50: float = 0.0
    latency_us_p95: float = 0.0

    # --- gpu ---
    gpu_util_pct: float = 0.0
    power_avg_watts: float = 0.0
    vram_peak_mb: float = 0.0

    # --- meta ---
    status: str = "pending"
    error_msg: str | None = None
    gpu_name: str = ""
    driver_version: str = ""
    num_iterations: int = 0
    num_warmup: int = 0
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict:
        return asdict(self)


def compute_gemm_metrics(
    m: int, k: int, n: int, latency_s: float, precision: str
) -> dict[str, float]:
    """Compute TFLOPS, bandwidth, arithmetic intensity, and % of peak.

    FLOP count: 2*M*K*N (multiply-accumulate)
    Read bytes: elem_size * (M*K + K*N)
    Write bytes: 2 * M * N (output always FP16/BF16)
    """
    flops = 2.0 * m * k * n
    tflops = flops / (latency_s * 1e12) if latency_s > 0 else 0.0

    elem_size = _ELEM_BYTES.get(precision, 2)
    read_bytes = elem_size * (m * k + k * n)
    write_bytes = 2 * m * n  # output in FP16
    total_bytes = read_bytes + write_bytes
    bandwidth_gbs = total_bytes / (latency_s * 1e9) if latency_s > 0 else 0.0

    arithmetic_intensity = flops / total_bytes if total_bytes > 0 else 0.0

    peak_key = "fp8_tflops" if precision == "fp8" else "fp16_tflops"
    peak = RTX_5070_PEAKS[peak_key]
    pct_peak = (tflops / peak) * 100.0 if peak > 0 else 0.0

    return {
        "tflops": tflops,
        "pct_peak": pct_peak,
        "bandwidth_gbs": bandwidth_gbs,
        "arithmetic_intensity": arithmetic_intensity,
    }


def run_kernel_benchmark(
    kernel_fn: Callable[[], None],
    num_warmup: int = 20,
    num_iterations: int = 100,
) -> tuple[list[float], dict]:
    """Run a kernel function with warmup and timing.

    Returns (latencies_s, gpu_stats_dict) where latencies_s is a list
    of per-iteration latencies in seconds.
    """
    # Warmup — cuBLAS autotuning caches best algorithm
    for _ in range(num_warmup):
        kernel_fn()
    torch.cuda.synchronize()

    # Start GPU monitoring
    monitor = GPUMonitor()
    monitor.start()

    latencies_s: list[float] = []
    for _ in range(num_iterations):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        kernel_fn()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        latencies_s.append(t1 - t0)

    gpu_stats = monitor.stop()

    stats = {
        "gpu_util_pct": gpu_stats.gpu_util_avg,
        "power_avg_watts": gpu_stats.power_avg_w,
        "vram_peak_mb": gpu_stats.mem_peak_mb,
        "gpu_name": gpu_stats.gpu_name,
        "driver_version": gpu_stats.driver_version,
    }
    return latencies_s, stats


def latency_stats_us(latencies_s: list[float]) -> dict[str, float]:
    """Compute mean, p50, p95 in microseconds from seconds list."""
    us = [t * 1e6 for t in latencies_s]
    s = sorted(us)
    n = len(s)
    return {
        "mean": statistics.mean(s) if s else 0.0,
        "p50": s[n // 2] if s else 0.0,
        "p95": s[int(n * 0.95)] if s else 0.0,
    }
