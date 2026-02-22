"""Core benchmark runner with timing, warmup, and OOM handling."""

from __future__ import annotations

import time
from typing import Callable

import torch

from .config import BenchmarkConfig
from .gpu_monitor import GPUMonitor
from .metrics import BenchmarkResult, GenerateOutput, compute_latency_stats


def run_benchmark(
    generate_fn: Callable[[], GenerateOutput],
    config: BenchmarkConfig,
    input_tokens: int,
    model_vram_mb: float = 0.0,
) -> BenchmarkResult:
    """Run a benchmark with warmup, timing, and GPU monitoring.

    ``generate_fn`` must be a zero-argument callable that returns a
    :class:`GenerateOutput` with the number of tokens produced and
    (optionally) the time-to-first-token in milliseconds.
    """
    gpu_monitor = GPUMonitor()
    base_kwargs = dict(
        backend=config.backend.value,
        precision=config.precision.value,
        model_id=config.get_model_id(),
        batch_size=config.batch_size,
        prompt_length=config.prompt_length.value,
        input_tokens=input_tokens,
        output_tokens=config.output_tokens,
        run_id=config.run_id,
    )

    try:
        # -- warmup --
        for _ in range(config.num_warmup):
            generate_fn()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        # -- start monitoring --
        gpu_monitor.start()

        latencies_ms: list[float] = []
        ttfts_ms: list[float] = []
        total_output_tokens = 0

        overall_start = time.perf_counter()

        for _ in range(config.num_iterations):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            result = generate_fn()
            torch.cuda.synchronize()
            t1 = time.perf_counter()

            latencies_ms.append((t1 - t0) * 1000)
            total_output_tokens += result.num_tokens
            if result.ttft_ms is not None:
                ttfts_ms.append(result.ttft_ms)

        overall_time_s = time.perf_counter() - overall_start

        # -- stop monitoring --
        gpu_stats = gpu_monitor.stop()

        # -- compute metrics --
        lat = compute_latency_stats(latencies_ms)
        ttft = compute_latency_stats(ttfts_ms)
        throughput = total_output_tokens / overall_time_s if overall_time_s > 0 else 0
        vram_peak_torch = torch.cuda.max_memory_allocated() / (1024**2)
        vram_peak = max(vram_peak_torch, gpu_stats.mem_peak_mb)
        power_avg = gpu_stats.power_avg_w
        energy_per_token = (
            (power_avg * overall_time_s * 1000) / total_output_tokens
            if total_output_tokens > 0
            else 0
        )

        return BenchmarkResult(
            **base_kwargs,
            throughput_tok_s=throughput,
            latency_p50_ms=lat["p50"],
            latency_p95_ms=lat["p95"],
            ttft_ms=ttft["p50"],
            total_time_s=overall_time_s,
            vram_peak_mb=vram_peak,
            vram_model_mb=model_vram_mb,
            gpu_util_pct=gpu_stats.gpu_util_avg,
            power_avg_watts=power_avg,
            energy_per_token_mj=energy_per_token,
            status="success",
            gpu_name=gpu_stats.gpu_name,
            driver_version=gpu_stats.driver_version,
            num_iterations=config.num_iterations,
        )

    except torch.cuda.OutOfMemoryError:
        gpu_monitor.stop()
        vram_at_oom = torch.cuda.max_memory_allocated() / (1024**2)
        torch.cuda.empty_cache()
        return BenchmarkResult(
            **base_kwargs,
            vram_peak_mb=vram_at_oom,
            vram_model_mb=model_vram_mb,
            status="oom",
            error_msg=f"CUDA OOM at {vram_at_oom:.0f} MB",
        )

    except Exception as e:
        gpu_monitor.stop()
        torch.cuda.empty_cache()
        return BenchmarkResult(
            **base_kwargs,
            status="error",
            error_msg=str(e),
        )
