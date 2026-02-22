"""Background GPU monitoring via pynvml (power, utilization, memory)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass


@dataclass
class GPUSample:
    timestamp: float
    gpu_util: int  # 0-100 %
    mem_util: int  # 0-100 %
    mem_used_mb: float
    mem_total_mb: float
    power_w: float


@dataclass
class GPUSummary:
    gpu_name: str = ""
    driver_version: str = ""
    gpu_util_avg: float = 0.0
    mem_peak_mb: float = 0.0
    power_avg_w: float = 0.0
    power_max_w: float = 0.0
    num_samples: int = 0


class GPUMonitor:
    """Polls NVML in a background thread at a configurable interval."""

    def __init__(self, device_index: int = 0, interval_ms: int = 100):
        self.device_index = device_index
        self.interval = interval_ms / 1000.0
        self._running = False
        self._thread: threading.Thread | None = None
        self.samples: list[GPUSample] = []
        self._handle = None
        self._gpu_name = ""
        self._driver_version = ""

    def start(self) -> None:
        try:
            from pynvml import (
                nvmlDeviceGetHandleByIndex,
                nvmlDeviceGetName,
                nvmlInit,
                nvmlSystemGetDriverVersion,
            )

            nvmlInit()
            self._handle = nvmlDeviceGetHandleByIndex(self.device_index)
            name = nvmlDeviceGetName(self._handle)
            self._gpu_name = name if isinstance(name, str) else name.decode()
            drv = nvmlSystemGetDriverVersion()
            self._driver_version = drv if isinstance(drv, str) else drv.decode()
        except Exception:
            self._handle = None
            return

        self.samples = []
        self._running = True
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def _poll(self) -> None:
        from pynvml import (
            nvmlDeviceGetMemoryInfo,
            nvmlDeviceGetPowerUsage,
            nvmlDeviceGetUtilizationRates,
        )

        while self._running:
            try:
                util = nvmlDeviceGetUtilizationRates(self._handle)
                mem = nvmlDeviceGetMemoryInfo(self._handle)
                power = nvmlDeviceGetPowerUsage(self._handle) / 1000.0  # mW → W
                self.samples.append(
                    GPUSample(
                        timestamp=time.time(),
                        gpu_util=util.gpu,
                        mem_util=util.memory,
                        mem_used_mb=mem.used / (1024**2),
                        mem_total_mb=mem.total / (1024**2),
                        power_w=power,
                    )
                )
            except Exception:
                pass
            time.sleep(self.interval)

    def stop(self) -> GPUSummary:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        try:
            from pynvml import nvmlShutdown

            nvmlShutdown()
        except Exception:
            pass
        return self.summarize()

    def summarize(self) -> GPUSummary:
        if not self.samples:
            return GPUSummary(
                gpu_name=self._gpu_name,
                driver_version=self._driver_version,
            )
        return GPUSummary(
            gpu_name=self._gpu_name,
            driver_version=self._driver_version,
            gpu_util_avg=sum(s.gpu_util for s in self.samples) / len(self.samples),
            mem_peak_mb=max(s.mem_used_mb for s in self.samples),
            power_avg_w=sum(s.power_w for s in self.samples) / len(self.samples),
            power_max_w=max(s.power_w for s in self.samples),
            num_samples=len(self.samples),
        )
