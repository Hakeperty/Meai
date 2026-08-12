"""System RAM accounting — including container limits.

This matters more here than in most projects. The whole reason an 8B model runs
on a 6 GB card is that `n_gpu_layers` pushes the rest into **system RAM**. In a
container, "system RAM" is whatever the cgroup allows, which is often far less
than the host has. A container limited to 4 GB will OOM-kill llama-server
halfway through a meeting, and the symptom (exit code 137, no message) points
nowhere useful.

So: detect the real limit, state the requirement, and warn before the kill.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

_MB = 1024 * 1024

# Qwen3-8B shape. Only used for RAM estimates; a different model needs
# different numbers, which is why they are named rather than inlined.
DEFAULT_LAYERS = 36
KV_KIB_PER_TOKEN_FP16 = 144


@dataclass
class MemoryReport:
    host_total_mb: float
    available_mb: float
    container_limit_mb: float | None

    @property
    def usable_mb(self) -> float:
        """What this process can actually count on."""
        if self.container_limit_mb:
            return min(self.container_limit_mb, self.host_total_mb)
        return self.host_total_mb

    @property
    def in_container(self) -> bool:
        return self.container_limit_mb is not None

    def summary(self) -> str:
        if self.in_container:
            return (
                f"{self.usable_mb / 1024:.1f} GB usable "
                f"(container limit; host has {self.host_total_mb / 1024:.1f} GB)"
            )
        return (
            f"{self.host_total_mb / 1024:.1f} GB total, "
            f"{self.available_mb / 1024:.1f} GB available"
        )


def _read_int(path: Path) -> int | None:
    try:
        value = path.read_text().strip()
    except Exception:
        return None
    if value in ("max", "-1", ""):
        return None
    try:
        number = int(value)
    except ValueError:
        return None
    # cgroup v1 reports an absurd sentinel instead of "unlimited".
    return None if number >= 2**62 else number


def container_limit_mb() -> float | None:
    """The cgroup memory limit, if this process is inside one."""
    for path in (
        Path("/sys/fs/cgroup/memory.max"),                        # cgroup v2
        Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),      # cgroup v1
    ):
        value = _read_int(path)
        if value:
            return value / _MB
    return None


def host_memory() -> tuple[float, float]:
    """(total_mb, available_mb) for the host, best effort per platform."""
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        values: dict[str, int] = {}
        for line in meminfo.read_text().splitlines():
            key, _, rest = line.partition(":")
            parts = rest.split()
            if parts:
                try:
                    values[key] = int(parts[0])  # kB
                except ValueError:
                    continue
        total = values.get("MemTotal", 0) / 1024
        available = values.get("MemAvailable", total * 1024) / 1024
        return total, available

    if os.name == "nt":
        import ctypes

        class _Status(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _Status()
        status.dwLength = ctypes.sizeof(_Status)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return status.ullTotalPhys / _MB, status.ullAvailPhys / _MB

    return 0.0, 0.0


def memory_report() -> MemoryReport:
    total, available = host_memory()
    return MemoryReport(
        host_total_mb=total, available_mb=available, container_limit_mb=container_limit_mb()
    )


# --------------------------------------------------------------------------


def model_file_mb(path: Path) -> float:
    try:
        return Path(path).stat().st_size / _MB
    except OSError:
        return 0.0


def estimate_host_ram_mb(
    model_mb: float,
    n_gpu_layers: int,
    ctx_size: int,
    layers: int = DEFAULT_LAYERS,
    kv_quantised: bool = True,
    overhead_mb: float = 1500.0,
) -> float:
    """RAM llama.cpp needs for the layers it did *not* put on the GPU.

    Weights and KV cache both follow the split: a layer living in system RAM
    keeps its KV cache there too. The overhead term covers the process, the
    tokenizer, and compute buffers.
    """
    on_cpu = max(0, layers - min(n_gpu_layers, layers)) / max(1, layers)
    kv_kib = KV_KIB_PER_TOKEN_FP16 / (2 if kv_quantised else 1)
    kv_mb = ctx_size * kv_kib / 1024
    return model_mb * on_cpu + kv_mb * on_cpu + overhead_mb


def recommend_n_gpu_layers(
    model_mb: float,
    vram_budget_mb: float,
    ram_budget_mb: float,
    ctx_size: int,
    layers: int = DEFAULT_LAYERS,
    kv_quantised: bool = True,
) -> int:
    """Largest layer count that fits *both* budgets.

    More layers on the GPU is faster but needs more VRAM; fewer needs more RAM.
    In a memory-capped container the RAM side is usually the binding one, which
    is the opposite of the assumption on a 32 GB desktop.
    """
    kv_kib = KV_KIB_PER_TOKEN_FP16 / (2 if kv_quantised else 1)
    kv_total_mb = ctx_size * kv_kib / 1024
    per_layer_vram = model_mb / layers + kv_total_mb / layers

    best = 0
    for candidate in range(layers + 1):
        vram = candidate * per_layer_vram + 300
        ram = estimate_host_ram_mb(
            model_mb, candidate, ctx_size, layers, kv_quantised
        )
        if vram <= vram_budget_mb and ram <= ram_budget_mb:
            best = candidate
    return best
