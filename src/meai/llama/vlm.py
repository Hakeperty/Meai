"""Vision captioning via llama.cpp's ``llama-mtmd-cli``.

Runs as its own short-lived process per image. That is deliberate: on a 6 GB
card the VLM cannot share the GPU with anything else, and a process that exits
is the only way to be certain its VRAM went back.

This is the heaviest optional part of the pipeline. It only earns its keep for
charts whose underlying numbers are not available anywhere as text — if a
spreadsheet exists, parse the spreadsheet instead.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

from ..config import VlmConfig
from ..paths import LLAMA_DIR, LLAMA_MTMD_CLI, rel
from ..prompts import VLM_CAPTION_PROMPT

_ANSI = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")


class VlmUnavailable(RuntimeError):
    pass


def check_available(cfg: VlmConfig, resolve) -> None:
    if not LLAMA_MTMD_CLI.exists():
        raise VlmUnavailable(
            f"{rel(LLAMA_MTMD_CLI)} not found — run `python -m meai.tools.fetch llama`"
        )
    for attr in ("model_file", "mmproj_file"):
        path = resolve(getattr(cfg, attr))
        if not path.exists():
            raise VlmUnavailable(
                f"{rel(path)} not found — run `python -m meai.tools.fetch vlm`"
            )


def caption(
    image: Path, cfg: VlmConfig, resolve, prompt: str = VLM_CAPTION_PROMPT, timeout: int = 900
) -> str:
    """Return a text description of ``image``. Raises on failure; never guesses."""
    check_available(cfg, resolve)
    args = [
        str(LLAMA_MTMD_CLI),
        "-m", str(resolve(cfg.model_file)),
        "--mmproj", str(resolve(cfg.mmproj_file)),
        "--image", str(image),
        "-p", prompt,
        "-ngl", str(cfg.n_gpu_layers),
        "-c", str(cfg.ctx_size),
        "--temp", "0.1",
        "-no-cnv",
    ]
    env = dict(os.environ)
    env["PATH"] = str(LLAMA_DIR) + os.pathsep + env.get("PATH", "")
    proc = subprocess.run(
        args, capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout, env=env, cwd=str(LLAMA_DIR),
    )
    if proc.returncode != 0:
        tail = (proc.stderr or "").strip().splitlines()[-15:]
        raise VlmUnavailable(
            f"llama-mtmd-cli failed on {image.name} (exit {proc.returncode}):\n"
            + "\n".join(tail)
        )
    return _clean(proc.stdout or "")


def _clean(text: str) -> str:
    text = _ANSI.sub("", text)
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        # mtmd-cli interleaves a little progress noise on stdout.
        if not stripped or stripped.startswith(("encoding image", "image encoded", "main:")):
            continue
        lines.append(line.rstrip())
    return "\n".join(lines).strip()
