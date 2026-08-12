"""Repo-anchored paths and cache redirection.

Everything this project downloads or produces lives under the repo root: model
weights, HuggingFace/torch caches, llama.cpp binaries, piper voices, work
products. Nothing is written to ``~/.cache`` or ``%LOCALAPPDATA%``. That makes
the folder zippable for a reviewer and deletable in one ``rm -rf``.

This module must be imported *before* torch / transformers / huggingface_hub,
because those read their cache env vars at import time. ``meai/__init__.py``
does that, so importing anything from ``meai`` is enough.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

__all__ = [
    "ROOT", "MODELS", "HF_CACHE", "VENDOR", "LLAMA_DIR", "LLAMA_SERVER",
    "PIPER_VOICES", "DATA", "FIXTURES", "WORK", "LOGS", "SLOT_CACHE",
    "PROFILES", "ensure_dirs", "ensure_cuda_dlls", "rel",
]


def _find_root() -> Path:
    override = os.environ.get("MEAI_ROOT")
    if override:
        return Path(override).resolve()
    # src/meai/paths.py -> src/meai -> src -> <root>
    here = Path(__file__).resolve()
    candidate = here.parents[2]
    if (candidate / "pyproject.toml").exists():
        return candidate
    # Installed non-editable: fall back to CWD, but only if it looks like us.
    cwd = Path.cwd().resolve()
    if (cwd / "pyproject.toml").exists() and (cwd / "profiles").is_dir():
        return cwd
    raise RuntimeError(
        "Cannot locate the meai repo root. Install with `uv pip install -e .` "
        "from the repo, or set MEAI_ROOT to the folder containing pyproject.toml."
    )


ROOT: Path = _find_root()

MODELS: Path = ROOT / "models"
HF_CACHE: Path = MODELS / "hf"
TORCH_HOME: Path = MODELS / "torch"
LLM_DIR: Path = MODELS / "llm"
VLM_DIR: Path = MODELS / "vlm"

VENDOR: Path = ROOT / "vendor"
LLAMA_DIR: Path = VENDOR / "llama.cpp"
PIPER_VOICES: Path = VENDOR / "piper-voices"

DATA: Path = ROOT / "data"
FIXTURES: Path = DATA / "fixtures"
WORK: Path = DATA / "work"
LOGS: Path = DATA / "logs"
SLOT_CACHE: Path = DATA / "cache" / "slots"
INDEX_DIR: Path = DATA / "index"

PROFILES: Path = ROOT / "profiles"

_EXE = ".exe" if sys.platform == "win32" else ""
LLAMA_SERVER: Path = LLAMA_DIR / f"llama-server{_EXE}"
LLAMA_MTMD_CLI: Path = LLAMA_DIR / f"llama-mtmd-cli{_EXE}"


def _redirect_caches() -> None:
    """Point every third-party cache at ``models/``. Idempotent."""
    hf = str(HF_CACHE)
    env = {
        "HF_HOME": hf,
        "HF_HUB_CACHE": str(HF_CACHE / "hub"),
        "HUGGINGFACE_HUB_CACHE": str(HF_CACHE / "hub"),
        "TRANSFORMERS_CACHE": str(HF_CACHE / "hub"),
        "SENTENCE_TRANSFORMERS_HOME": hf,
        "TORCH_HOME": str(TORCH_HOME),
        "PYANNOTE_CACHE": str(HF_CACHE / "pyannote"),
        "SPEECHBRAIN_CACHE": str(HF_CACHE / "speechbrain"),
        "XDG_CACHE_HOME": str(MODELS / "xdg"),
        "MPLCONFIGDIR": str(MODELS / "mpl"),
        "NUMBA_CACHE_DIR": str(MODELS / "numba"),
        "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
        # Keep telemetry off; this is meant to be an offline tool.
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "DO_NOT_TRACK": "1",
    }
    for key, value in env.items():
        os.environ[key] = value


_redirect_caches()


def _force_utf8_io() -> None:
    """Make stdout/stderr UTF-8 regardless of the console code page.

    Windows consoles still default to cp1252 here, which cannot encode å, ä or
    ö — so printing a Swedish transcript raises UnicodeEncodeError halfway
    through a stage. Fix it once, at import, for this process and its children.
    """
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    for stream in (sys.stdout, sys.stderr):
        try:
            if stream is not None and getattr(stream, "encoding", "").lower() not in (
                "utf-8", "utf8"
            ):
                stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except Exception:
            pass


_force_utf8_io()


def ensure_dirs() -> None:
    """Create the writable directories. Cheap; safe to call repeatedly."""
    for path in (
        MODELS, HF_CACHE, TORCH_HOME, LLM_DIR, VLM_DIR, VENDOR, LLAMA_DIR,
        PIPER_VOICES, DATA, FIXTURES, WORK, LOGS, SLOT_CACHE, INDEX_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


_CUDA_DLLS_READY = False


def ensure_cuda_dlls() -> None:
    """Make the pip-installed CUDA libs importable by CTranslate2 on Windows.

    faster-whisper needs cuBLAS and cuDNN next to it. We install them as wheels
    (so they land inside ``.venv`` and stay in-folder) but Windows will not find
    the DLLs unless their directories are registered explicitly.
    """
    global _CUDA_DLLS_READY
    if _CUDA_DLLS_READY or sys.platform != "win32":
        _CUDA_DLLS_READY = True
        return

    import site

    roots: list[Path] = []
    for base in {*site.getsitepackages(), site.getusersitepackages()}:
        nvidia = Path(base) / "nvidia"
        if nvidia.is_dir():
            roots.append(nvidia)

    added = 0
    for nvidia in roots:
        for bindir in sorted(nvidia.glob("*/bin")):
            if any(bindir.glob("*.dll")):
                os.add_dll_directory(str(bindir))
                os.environ["PATH"] = str(bindir) + os.pathsep + os.environ["PATH"]
                added += 1
    _CUDA_DLLS_READY = True
    if added == 0:
        # Not fatal: a system-wide CUDA install may already be on PATH.
        pass


def rel(path: Path | str) -> str:
    """Render a path relative to the repo root, for readable logs."""
    p = Path(path)
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)
