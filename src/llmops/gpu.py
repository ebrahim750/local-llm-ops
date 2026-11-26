"""Optional GPU sampling through nvidia-smi.

Every function returns None when nvidia-smi is unavailable, so the benchmark
still runs on CPU-only boxes and on servers without driver access.
"""

from __future__ import annotations

import shutil
import subprocess
import threading
from dataclasses import dataclass, field

_QUERY = "memory.used,memory.total,utilization.gpu"


@dataclass
class GpuSample:
    """Peak values observed while a benchmark was running."""

    peak_memory_mib: int = 0
    total_memory_mib: int = 0
    peak_utilization_pct: int = 0
    samples: int = 0
    _series: list[tuple[int, int, int]] = field(default_factory=list, repr=False)


def available() -> bool:
    """True when nvidia-smi is on PATH."""
    return shutil.which("nvidia-smi") is not None


def _read_once() -> tuple[int, int, int] | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={_QUERY}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return None
    if not out:
        return None
    used, total, util = (int(float(part)) for part in out.splitlines()[0].split(","))
    return used, total, util


class GpuSampler:
    """Samples peak GPU usage in a background thread for the run's duration."""

    def __init__(self, interval: float = 0.2) -> None:
        self.interval = interval
        self.result = GpuSample()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> GpuSampler:
        if available() and _read_once() is not None:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)

    def _loop(self) -> None:
        while not self._stop.is_set():
            reading = _read_once()
            if reading is not None:
                used, total, util = reading
                self.result.peak_memory_mib = max(self.result.peak_memory_mib, used)
                self.result.total_memory_mib = total
                self.result.peak_utilization_pct = max(self.result.peak_utilization_pct, util)
                self.result.samples += 1
            self._stop.wait(self.interval)
