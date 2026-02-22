"""Benchmark result dataclass and metric computation helpers."""

from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import NamedTuple


class GenerateOutput(NamedTuple):
    """Return type for generate functions passed to the runner."""

    num_tokens: int
    ttft_ms: float | None = None


@dataclass
class BenchmarkResult:
    # --- config ---
    backend: str
    precision: str
    model_id: str
    batch_size: int
    prompt_length: str
    input_tokens: int
    output_tokens: int

    # --- timing ---
    throughput_tok_s: float = 0.0
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    ttft_ms: float = 0.0
    total_time_s: float = 0.0

    # --- gpu ---
    vram_peak_mb: float = 0.0
    vram_model_mb: float = 0.0
    gpu_util_pct: float = 0.0
    power_avg_watts: float = 0.0
    energy_per_token_mj: float = 0.0

    # --- meta ---
    status: str = "pending"
    error_msg: str | None = None
    compilation_time_s: float | None = None
    gpu_name: str = ""
    driver_version: str = ""
    run_id: str = ""
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    num_iterations: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def compute_latency_stats(latencies_ms: list[float]) -> dict[str, float]:
    """Compute p50, p95, mean from a list of latencies in milliseconds."""
    if not latencies_ms:
        return {"p50": 0.0, "p95": 0.0, "mean": 0.0}
    s = sorted(latencies_ms)
    n = len(s)
    return {
        "p50": s[n // 2],
        "p95": s[int(n * 0.95)],
        "mean": statistics.mean(s),
    }
