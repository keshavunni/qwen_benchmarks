"""Core benchmark runner with timing, warmup, and OOM handling."""

from __future__ import annotations

import time
from typing import Callable

from .config import BenchmarkConfig
from .gpu_monitor import GPUMonitor
from .metrics import BenchmarkResult, GenerateOutput, compute_latency_stats

# -- torch compatibility layer --
# Backends like Modular MAX run without torch in the environment.
# These helpers keep the runner working in both cases.
try:
    import torch

    _HAS_TORCH_CUDA = torch.cuda.is_available()
except ImportError:
    torch = None  # type: ignore[assignment]
    _HAS_TORCH_CUDA = False

_TORCH_OOM_ERROR = torch.cuda.OutOfMemoryError if _HAS_TORCH_CUDA else None


def _cuda_sync() -> None:
    if _HAS_TORCH_CUDA:
        torch.cuda.synchronize()


def _cuda_reset_peak() -> None:
    if _HAS_TORCH_CUDA:
        torch.cuda.reset_peak_memory_stats()


def _cuda_peak_mb() -> float:
    if _HAS_TORCH_CUDA:
        return torch.cuda.max_memory_allocated() / (1024**2)
    return 0.0


def _cuda_empty_cache() -> None:
    if _HAS_TORCH_CUDA:
        torch.cuda.empty_cache()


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
        _cuda_sync()
        _cuda_reset_peak()

        # -- start monitoring --
        gpu_monitor.start()

        latencies_ms: list[float] = []
        ttfts_ms: list[float] = []
        total_output_tokens = 0

        overall_start = time.perf_counter()

        for _ in range(config.num_iterations):
            _cuda_sync()
            t0 = time.perf_counter()
            result = generate_fn()
            _cuda_sync()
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
        vram_peak_torch = _cuda_peak_mb()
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

    except Exception as e:
        gpu_monitor.stop()
        # Check for CUDA OOM (only when torch is available)
        if _TORCH_OOM_ERROR is not None and isinstance(e, _TORCH_OOM_ERROR):
            vram_at_oom = _cuda_peak_mb()
            _cuda_empty_cache()
            return BenchmarkResult(
                **base_kwargs,
                vram_peak_mb=vram_at_oom,
                vram_model_mb=model_vram_mb,
                status="oom",
                error_msg=f"CUDA OOM at {vram_at_oom:.0f} MB",
            )
        _cuda_empty_cache()
        return BenchmarkResult(
            **base_kwargs,
            status="error",
            error_msg=str(e),
        )
