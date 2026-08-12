"""llama-server lifecycle, prompt-cache control, and completion calls.

Why llama-server rather than a Python binding:

* ``--n-gpu-layers`` is the knob that makes an 8B model fit in 6 GB, and here
  it is explicit rather than inferred.
* The KV cache lives in a *slot* that survives between requests, so a prompt
  whose prefix matches the cached tokens skips prefill entirely. On a 1660
  Super, prefilling a 30k-token meeting takes minutes; doing that once instead
  of once per question is the single biggest performance decision in this
  project.
* Slots can be written to disk and restored, so the prefill survives a restart.

Prompt layout is chosen to make that cache work (see :class:`PrefixCache`):

    [system][full meeting transcript][turn 1 Q+A]...[turn N-1 Q+A][docs][turn N Q]
    \\________________ grows monotonically, always cached _______/ \\_ re-prefilled _/

Retrieved documents go *after* the history and *before* the current question,
so a different retrieval on this turn never invalidates anything earlier.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import signal
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import httpx

from ..config import LlmConfig
from ..paths import LLAMA_DIR, LLAMA_SERVER, LOGS, SLOT_CACHE, rel

_SETUP_HINT = """\
llama-server was not found at {path}.

Everything this project needs lives inside the repo — run the setup script to
fetch the llama.cpp CUDA build into ./vendor/llama.cpp/:

    powershell -ExecutionPolicy Bypass -File scripts/setup.ps1

or fetch just the binaries:

    powershell -ExecutionPolicy Bypass -File scripts/fetch_llama.ps1
"""


class LlamaServerMissing(FileNotFoundError):
    pass


class LlamaServerError(RuntimeError):
    pass


def _free_port(preferred: int, host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, preferred))
            return preferred
        except OSError:
            pass
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


_HELP_CACHE: set[str] | None = None


def _supported_flags(binary: Path) -> set[str]:
    """Ask the binary which flags it accepts.

    llama.cpp renames flags between builds (``--flash-attn`` went from a boolean
    switch to taking on/off/auto, for one). Probing once beats crashing on
    startup with an unhelpful usage dump.
    """
    global _HELP_CACHE
    if _HELP_CACHE is not None:
        return _HELP_CACHE
    text = _help_text(binary)
    flags = set()
    for token in text.replace(",", " ").split():
        if token.startswith("--"):
            flags.add(token.split("=")[0].strip())
    _HELP_CACHE = flags
    return flags


@dataclass
class PrefixCache:
    """Bookkeeping for the cached, never-changing part of the prompt."""

    key: str
    tokens: int = 0
    prefilled: bool = False
    restored_from_disk: bool = False

    @property
    def filename(self) -> str:
        return f"prefix-{self.key}.bin"


class LlamaServer:
    """Start, own, and talk to one llama-server process."""

    def __init__(
        self,
        llm: LlmConfig,
        *,
        host: str = "127.0.0.1",
        port: int = 8127,
        cache_reuse: int = 256,
        model_path: Path | None = None,
        slot_save_path: Path | None = None,
        startup_timeout_s: int = 600,
        request_timeout_s: int = 900,
        log_name: str = "llama-server",
        binary: Path | None = None,
        extra_args: list[str] | None = None,
    ) -> None:
        self.llm = llm
        self.binary = Path(binary or LLAMA_SERVER)
        self.model_path = Path(model_path) if model_path else Path(llm.model_file)
        self.host = host
        self.port = port
        self.cache_reuse = cache_reuse
        self.slot_save_path = Path(slot_save_path or SLOT_CACHE)
        self.startup_timeout_s = startup_timeout_s
        self.request_timeout_s = request_timeout_s
        self.extra_args = list(extra_args or [])
        self.log_path = LOGS / f"{log_name}.log"
        self.proc: subprocess.Popen | None = None
        self._client: httpx.Client | None = None
        self._log_fh = None

    # -- lifecycle --------------------------------------------------------
    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def _check_paths(self) -> None:
        if not self.binary.exists():
            raise LlamaServerMissing(_SETUP_HINT.format(path=self.binary))
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"GGUF model not found: {self.model_path}\n"
                "Run: powershell -ExecutionPolicy Bypass -File scripts/fetch_models.ps1"
            )

    def _build_args(self) -> list[str]:
        flags = _supported_flags(self.binary)
        llm = self.llm
        args: list[str] = [
            str(self.binary),
            "-m", str(self.model_path),
            "--host", self.host,
            "--port", str(self.port),
            "-c", str(llm.ctx_size),
            "-ngl", str(llm.n_gpu_layers),
            "-t", str(llm.threads),
            "--parallel", "1",
        ]
        if "--cache-type-k" in flags:
            args += ["--cache-type-k", llm.cache_type_k, "--cache-type-v", llm.cache_type_v]
        if "--flash-attn" in flags:
            # Newer builds take a value; older ones are a bare switch.
            args += ["--flash-attn", llm.flash_attn] if _flag_takes_value(
                self.binary, "--flash-attn"
            ) else ["--flash-attn"]
        if "--cache-reuse" in flags:
            args += ["--cache-reuse", str(self.cache_reuse)]
        if "--slot-save-path" in flags:
            self.slot_save_path.mkdir(parents=True, exist_ok=True)
            args += ["--slot-save-path", str(self.slot_save_path)]
        if "--slots" in flags:
            args += ["--slots"]
        if "--no-webui" in flags:
            args += ["--no-webui"]
        args += self.extra_args
        return args

    def start(self) -> LlamaServer:
        self._check_paths()
        self.port = _free_port(self.port, self.host)
        args = self._build_args()

        LOGS.mkdir(parents=True, exist_ok=True)
        self._log_fh = self.log_path.open("w", encoding="utf-8", errors="replace")
        self._log_fh.write(" ".join(args) + "\n\n")
        self._log_fh.flush()

        env = dict(os.environ)
        # The CUDA runtime DLLs ship next to the binary in the vendored build.
        env["PATH"] = str(self.binary.parent) + os.pathsep + env.get("PATH", "")

        creationflags = 0
        if platform.system() == "Windows":
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP

        print(
            f"      llama-server: {rel(self.model_path)} "
            f"ngl={self.llm.n_gpu_layers} ctx={self.llm.ctx_size} port={self.port}"
        )
        self.proc = subprocess.Popen(
            args,
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=str(LLAMA_DIR if LLAMA_DIR.exists() else Path.cwd()),
            creationflags=creationflags,
        )
        self._client = httpx.Client(base_url=self.base_url, timeout=self.request_timeout_s)
        self._await_health()
        return self

    def _await_health(self) -> None:
        deadline = time.monotonic() + self.startup_timeout_s
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            if self.proc and self.proc.poll() is not None:
                raise LlamaServerError(
                    f"llama-server exited with code {self.proc.returncode} during startup.\n"
                    f"Log: {rel(self.log_path)}\n" + _tail(self.log_path)
                )
            try:
                r = self._client.get("/health", timeout=5.0)  # type: ignore[union-attr]
                if r.status_code == 200 and r.json().get("status") in ("ok", "no slot available"):
                    return
            except Exception as exc:  # not up yet
                last_error = exc
            time.sleep(0.5)
        self.stop()
        raise LlamaServerError(
            f"llama-server did not become healthy within {self.startup_timeout_s}s "
            f"(last error: {last_error}). Log: {rel(self.log_path)}\n" + _tail(self.log_path)
        )

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                if platform.system() == "Windows":
                    self.proc.send_signal(signal.CTRL_BREAK_EVENT)
                else:
                    self.proc.terminate()
                self.proc.wait(timeout=15)
            except Exception:
                self.proc.kill()
                try:
                    self.proc.wait(timeout=10)
                except Exception:
                    pass
        self.proc = None
        if self._client is not None:
            self._client.close()
            self._client = None
        if self._log_fh is not None:
            self._log_fh.close()
            self._log_fh = None

    def __enter__(self) -> LlamaServer:
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()

    # -- api --------------------------------------------------------------
    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            raise LlamaServerError("server is not running; call start() first")
        return self._client

    def tokenize(self, text: str) -> list[int]:
        r = self.client.post("/tokenize", json={"content": text})
        r.raise_for_status()
        return r.json().get("tokens", [])

    def token_count(self, text: str) -> int:
        return len(self.tokenize(text))

    def complete(
        self,
        prompt: str,
        *,
        max_tokens: int = 512,
        temperature: float | None = None,
        stop: list[str] | None = None,
        cache_prompt: bool = True,
        stream: bool = False,
    ) -> dict:
        """Raw ``/completion`` call. We build prompts ourselves so we control
        exactly which prefix is shared between turns."""
        payload: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": self.llm.temperature if temperature is None else temperature,
            "top_p": self.llm.top_p,
            "cache_prompt": cache_prompt,
            "stream": stream,
            "id_slot": 0,
        }
        if stop:
            payload["stop"] = stop
        r = self.client.post("/completion", json=payload)
        r.raise_for_status()
        return r.json()

    def stream_complete(
        self,
        prompt: str,
        *,
        max_tokens: int = 512,
        temperature: float | None = None,
        stop: list[str] | None = None,
    ) -> Iterator[str]:
        payload: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": self.llm.temperature if temperature is None else temperature,
            "top_p": self.llm.top_p,
            "cache_prompt": True,
            "stream": True,
            "id_slot": 0,
        }
        if stop:
            payload["stop"] = stop
        with self.client.stream("POST", "/completion", json=payload) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line or not line.startswith("data: "):
                    continue
                chunk = json.loads(line[6:])
                piece = chunk.get("content", "")
                if piece:
                    yield piece
                if chunk.get("stop"):
                    break

    # -- prompt cache -----------------------------------------------------
    def prefix_key(self, prefix: str) -> str:
        h = hashlib.sha256()
        h.update(prefix.encode("utf-8"))
        h.update(f"|{self.model_path.name}|{self.llm.ctx_size}".encode())
        return h.hexdigest()[:16]

    def slot_file(self, cache: PrefixCache) -> Path:
        return self.slot_save_path / cache.filename

    def try_restore(self, cache: PrefixCache) -> bool:
        """Restore a previously saved KV cache for this prefix, if we have one."""
        if not self.slot_file(cache).exists():
            return False
        try:
            r = self.client.post(
                f"/slots/0?action=restore", json={"filename": cache.filename}, timeout=300.0
            )
            if r.status_code == 200:
                cache.prefilled = True
                cache.restored_from_disk = True
                cache.tokens = int(r.json().get("n_restored", cache.tokens) or cache.tokens)
                return True
        except Exception:
            pass
        return False

    def save_slot(self, cache: PrefixCache) -> bool:
        try:
            r = self.client.post(
                f"/slots/0?action=save", json={"filename": cache.filename}, timeout=300.0
            )
            return r.status_code == 200
        except Exception:
            return False

    def prefill(self, prefix: str, cache: PrefixCache | None = None) -> PrefixCache:
        """Materialise the KV cache for ``prefix``.

        Generates exactly one token — the point is the prefill, not the output.
        Subsequent completions whose prompt starts with ``prefix`` reuse it.
        """
        cache = cache or PrefixCache(key=self.prefix_key(prefix))
        if self.try_restore(cache):
            print(f"      prompt cache: restored {cache.tokens} tokens from disk")
            return cache
        started = time.perf_counter()
        result = self.complete(prefix, max_tokens=1, cache_prompt=True, temperature=0.0)
        elapsed = time.perf_counter() - started
        timings = result.get("timings", {}) or {}
        cache.tokens = int(timings.get("prompt_n", 0) or result.get("tokens_evaluated", 0) or 0)
        cache.prefilled = True
        saved = self.save_slot(cache)
        print(
            f"      prompt cache: prefilled {cache.tokens} tokens in {elapsed:.1f}s"
            + (" (saved to disk)" if saved else "")
        )
        return cache


_HELP_TEXT: str | None = None


def _help_text(binary: Path) -> str:
    """``--help`` output, fetched once per process."""
    global _HELP_TEXT
    if _HELP_TEXT is None:
        try:
            proc = subprocess.run(
                [str(binary), "--help"], capture_output=True, text=True, timeout=60
            )
            _HELP_TEXT = (proc.stdout or "") + (proc.stderr or "")
        except Exception:
            _HELP_TEXT = ""
    return _HELP_TEXT


def _flag_takes_value(binary: Path, flag: str) -> bool:
    text = _help_text(binary)
    for line in text.splitlines():
        if flag in line:
            after = line.split(flag, 1)[1].lstrip()
            return after[:1] in {"[", "<", "="} or after.startswith("on|") or after.startswith("N")
    return False


def _tail(path: Path, lines: int = 25) -> str:
    if not path.exists():
        return ""
    content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(content[-lines:])


def which_llama_server() -> Path | None:
    if LLAMA_SERVER.exists():
        return LLAMA_SERVER
    found = shutil.which("llama-server")
    return Path(found) if found else None
