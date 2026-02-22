"""JSONL result I/O with tier-based run directory structure.

Directory layout:
    results/
      tier1/
        runs/
          20260215_061225/
            results.jsonl
            meta.json
            plots/
              *.png
            summary.md
      tier2/
        runs/ ...
"""

from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

from .metrics import BenchmarkResult

RESULTS_ROOT = Path(__file__).resolve().parents[2] / "results"


def _collect_env_meta() -> dict:
    """Gather hardware and environment info for meta.json."""
    meta: dict = {
        "host": {
            "hostname": platform.node(),
            "os": platform.system(),
            "os_version": platform.release(),
            "python": platform.python_version(),
        },
    }
    try:
        import torch

        meta["torch"] = {
            "version": torch.__version__,
            "cuda_version": torch.version.cuda or "unknown",
            "cudnn_version": str(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else "N/A",
        }
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            meta["gpu"] = {
                "name": props.name,
                "compute_capability": f"{props.major}.{props.minor}",
                "sm": f"sm_{props.major}{props.minor}",
                "total_memory_mb": round(props.total_memory / (1024**2)),
            }
            try:
                import pynvml

                pynvml.nvmlInit()
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                meta["gpu"]["driver_version"] = pynvml.nvmlSystemGetDriverVersion()
                pynvml.nvmlShutdown()
            except Exception:
                meta["gpu"]["driver_version"] = "unknown"
    except ImportError:
        pass

    try:
        import transformers
        meta["transformers_version"] = transformers.__version__
    except ImportError:
        pass

    return meta


class ResultsWriter:
    """Write BenchmarkResults to a tier-based run directory.

    Creates:
        results/<tier>/runs/<timestamp>/results.jsonl
        results/<tier>/runs/<timestamp>/meta.json
    """

    def __init__(self, tier: str = "tier1", tag: str = "bench", settings: dict | None = None):
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.run_dir = RESULTS_ROOT / tier / "runs" / f"{ts}_{tag}"
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.path = self.run_dir / "results.jsonl"
        self._fh = open(self.path, "a")

        # Write meta.json
        meta = {
            "run_id": f"{ts}_{tag}",
            "tier": tier,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "settings": settings or {},
            "environment": _collect_env_meta(),
        }
        meta_path = self.run_dir / "meta.json"
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, default=str)

    @property
    def plots_dir(self) -> Path:
        """Return the plots subdirectory for this run, creating it if needed."""
        d = self.run_dir / "plots"
        d.mkdir(exist_ok=True)
        return d

    def write(self, result: BenchmarkResult) -> None:
        self._fh.write(json.dumps(result.to_dict()) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def load_results(path: str | Path) -> list[BenchmarkResult]:
    """Load BenchmarkResults from a JSONL file."""
    results = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            results.append(BenchmarkResult(**d))
    return results


def load_tier_results(tier: str = "tier1") -> list[BenchmarkResult]:
    """Load all results from every run under a tier."""
    tier_dir = RESULTS_ROOT / tier / "runs"
    results = []
    if not tier_dir.exists():
        return results
    for run_dir in sorted(tier_dir.iterdir()):
        jsonl = run_dir / "results.jsonl"
        if jsonl.exists():
            results.extend(load_results(jsonl))
    return results


def load_all_results(directory: str | Path | None = None) -> list[BenchmarkResult]:
    """Load all JSONL files recursively from results directory."""
    d = Path(directory) if directory else RESULTS_ROOT
    results = []
    for p in sorted(d.rglob("*.jsonl")):
        results.extend(load_results(p))
    return results


def get_latest_run_dir(tier: str = "tier1") -> Path | None:
    """Return the most recent run directory for a tier."""
    tier_dir = RESULTS_ROOT / tier / "runs"
    if not tier_dir.exists():
        return None
    runs = sorted(tier_dir.iterdir())
    return runs[-1] if runs else None
