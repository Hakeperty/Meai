"""VRAM instrumentation and budget enforcement.

Two jobs:

1. Measure peak VRAM per stage and record it, so "does this fit in 6 GB?" is a
   number in a log file rather than an opinion.
2. Enforce the 6 GB ceiling *on hardware that has more*, so the constraint is
   the tooling's job and not the developer's memory.

Measurement notes (these matter when reading the numbers):

* For in-process torch stages we report ``torch.cuda.max_memory_reserved``,
  which is what the allocator actually took from the driver.
* For subprocess stages (llama.cpp) we sample device-wide used memory via NVML
  in a background thread and subtract a baseline taken before the stage began.
  On Windows/WDDM, NVML usually cannot attribute memory per PID, so a second
  GPU consumer running at the same time will inflate the reading. Close other
  GPU apps before trusting a budget assertion.
"""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

from .paths import LOGS

_MB = 1024 * 1024


@dataclass
class VramReport:
    stage: str
    profile: str
    method: str
    baseline_mb: float
    peak_device_mb: float
    peak_process_mb: float | None
    attributed_mb: float
    budget_mb: int
    enforced: bool
    exceeded: bool
    duration_s: float

    def summary(self) -> str:
        verdict = "OVER BUDGET" if self.exceeded else "ok"
        return (
            f"[vram] {self.stage}: {self.attributed_mb:.0f} MB peak "
            f"(budget {self.budget_mb} MB, {verdict}) via {self.method} "
            f"in {self.duration_s:.1f}s"
        )


# --------------------------------------------------------------------------
# NVML
# --------------------------------------------------------------------------

_nvml_ready = False


def _nvml():
    global _nvml_ready
    try:
        import pynvml
    except ImportError:  # pragma: no cover - dependency is declared
        return None
    if not _nvml_ready:
        try:
            pynvml.nvmlInit()
            _nvml_ready = True
        except Exception:
            return None
    return pynvml


def device_used_mb(index: int = 0) -> float:
    """Device-wide used VRAM in MB, or 0.0 if NVML is unavailable."""
    pynvml = _nvml()
    if pynvml is None:
        return 0.0
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        return pynvml.nvmlDeviceGetMemoryInfo(handle).used / _MB
    except Exception:
        return 0.0


def device_total_mb(index: int = 0) -> float:
    pynvml = _nvml()
    if pynvml is None:
        return 0.0
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        return pynvml.nvmlDeviceGetMemoryInfo(handle).total / _MB
    except Exception:
        return 0.0


def device_name(index: int = 0) -> str:
    pynvml = _nvml()
    if pynvml is None:
        return "unknown"
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        name = pynvml.nvmlDeviceGetName(handle)
        return name.decode() if isinstance(name, bytes) else str(name)
    except Exception:
        return "unknown"


def _process_used_mb(index: int, pids: set[int]) -> float | None:
    """Per-PID VRAM, when the platform supports it (usually not on Windows)."""
    pynvml = _nvml()
    if pynvml is None:
        return None
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        procs = list(pynvml.nvmlDeviceGetComputeRunningProcesses(handle))
        procs += list(pynvml.nvmlDeviceGetGraphicsRunningProcesses(handle))
    except Exception:
        return None
    total = 0.0
    saw_any = False
    for p in procs:
        if p.pid not in pids:
            continue
        used = getattr(p, "usedGpuMemory", None)
        if used is None:
            return None  # WDDM: not reported, fall back to device delta
        saw_any = True
        total += used / _MB
    return total if saw_any else 0.0


class _Sampler(threading.Thread):
    def __init__(self, index: int, pids: set[int], interval: float = 0.1) -> None:
        super().__init__(daemon=True)
        self.index = index
        self.pids = pids
        self.interval = interval
        self.peak_device = 0.0
        self.peak_process: float | None = 0.0
        # NOT `_stop`: threading.Thread already uses that name internally, and
        # shadowing it breaks join().
        self._stop_event = threading.Event()

    def run(self) -> None:
        while not self._stop_event.is_set():
            self.peak_device = max(self.peak_device, device_used_mb(self.index))
            if self.peak_process is not None:
                proc = _process_used_mb(self.index, self.pids)
                if proc is None:
                    self.peak_process = None
                else:
                    self.peak_process = max(self.peak_process, proc)
            self._stop_event.wait(self.interval)

    def stop(self) -> None:
        self._stop_event.set()
        self.join(timeout=2.0)


# --------------------------------------------------------------------------
# Measurement
# --------------------------------------------------------------------------


class VramTracker:
    """Handle yielded by :func:`track`; lets a stage register child PIDs."""

    def __init__(self, sampler: _Sampler) -> None:
        self._sampler = sampler
        self.report: VramReport | None = None

    def watch_pid(self, pid: int) -> None:
        """Attribute a subprocess's VRAM to this stage."""
        self._sampler.pids.add(pid)


@contextmanager
def track(
    stage: str,
    *,
    profile: str = "",
    budget_mb: int = 0,
    enforce: bool = False,
    device_index: int = 0,
    torch_process: bool = False,
) -> Iterator[VramTracker]:
    """Measure peak VRAM for a stage and write it to ``data/logs/vram.jsonl``.

    ``torch_process=True`` additionally resets and reads torch's own allocator
    high-water mark, which is the accurate figure for stages 1 and 2.
    """
    torch_mod = None
    if torch_process:
        try:
            import torch as torch_mod  # type: ignore[no-redef]

            if torch_mod.cuda.is_available():
                torch_mod.cuda.reset_peak_memory_stats()
            else:
                torch_mod = None
        except Exception:
            torch_mod = None

    baseline = device_used_mb(device_index)
    sampler = _Sampler(device_index, {os.getpid()})
    sampler.start()
    tracker = VramTracker(sampler)
    started = time.perf_counter()
    try:
        yield tracker
    finally:
        duration = time.perf_counter() - started
        sampler.stop()

        peak_device = max(sampler.peak_device, baseline)
        peak_process = sampler.peak_process

        if torch_mod is not None:
            reserved = torch_mod.cuda.max_memory_reserved() / _MB
            method = "torch.max_memory_reserved"
            attributed = reserved
        elif peak_process:
            method = "nvml per-process"
            attributed = peak_process
        else:
            method = "nvml device delta"
            attributed = max(0.0, peak_device - baseline)

        report = VramReport(
            stage=stage,
            profile=profile,
            method=method,
            baseline_mb=round(baseline, 1),
            peak_device_mb=round(peak_device, 1),
            peak_process_mb=round(peak_process, 1) if peak_process else None,
            attributed_mb=round(attributed, 1),
            budget_mb=budget_mb,
            enforced=enforce,
            exceeded=bool(budget_mb) and attributed > budget_mb,
            duration_s=round(duration, 2),
        )
        tracker.report = report
        _append(report)
        print(report.summary(), flush=True)
        if report.exceeded and enforce:
            raise VramBudgetExceeded(report)


class VramBudgetExceeded(RuntimeError):
    def __init__(self, report: VramReport) -> None:
        self.report = report
        super().__init__(
            f"stage {report.stage!r} peaked at {report.attributed_mb:.0f} MB, "
            f"over the {report.budget_mb} MB budget. This will not run on the "
            f"6 GB target. Lower n_gpu_layers / ctx_size, or pick a smaller model."
        )


LOG_PATH = LOGS / "vram.jsonl"


def _append(report: VramReport) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"ts": time.time(), **asdict(report)}) + "\n")


def read_log(path: Path | None = None) -> list[dict]:
    path = path or LOG_PATH
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


# --------------------------------------------------------------------------
# Enforcement / simulation
# --------------------------------------------------------------------------


def simulate_ceiling(budget_mb: int, device_index: int = 0) -> bool:
    """Cap this process's CUDA allocator at ``budget_mb``.

    Makes a 16 GB dev card behave like the 6 GB target for torch-based stages:
    an over-budget allocation raises OOM here instead of on the user's machine.
    Returns False if torch/CUDA isn't available.
    """
    try:
        import torch
    except ImportError:
        return False
    if not torch.cuda.is_available():
        return False
    total = torch.cuda.get_device_properties(device_index).total_memory / _MB
    if total <= 0:
        return False
    fraction = min(1.0, budget_mb / total)
    torch.cuda.set_per_process_memory_fraction(fraction, device_index)
    print(
        f"[vram] simulating {budget_mb} MB ceiling on "
        f"{device_name(device_index)} ({total:.0f} MB) — fraction {fraction:.3f}",
        flush=True,
    )
    return True
