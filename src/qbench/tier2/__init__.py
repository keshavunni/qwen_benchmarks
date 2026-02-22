"""Tier 2 — Optimized inference engine benchmarks.

Shared utilities for engines that bypass PyTorch's CUDA allocator.
"""

from __future__ import annotations


def measure_vram_nvml(device_index: int = 0) -> float:
    """Return current GPU memory usage in MB via pynvml."""
    import pynvml

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
    mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
    pynvml.nvmlShutdown()
    return mem.used / (1024**2)


def estimate_model_vram(before_mb: float, after_mb: float) -> float:
    """Estimate model VRAM from before/after pynvml snapshots."""
    return max(0.0, after_mb - before_mb)
