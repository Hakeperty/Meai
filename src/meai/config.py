"""Hardware-profile configuration.

One pipeline, two profiles. ``target_1660s.yaml`` is the default everywhere,
including on the dev machine — the big card is a stopwatch, not a safety net.

Unknown keys are a hard error. A silently ignored typo in ``n_gpu_layers`` is
exactly the kind of thing that makes a stage quietly fall back to CPU and look
like "it's just slow today".
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, TypeVar, get_args, get_origin

import yaml

from .paths import PROFILES, ROOT

DEFAULT_PROFILE = "target_1660s"

T = TypeVar("T")


# --------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class TranscribeConfig:
    model: str = "KBLab/kb-whisper-medium"
    compute_type: str = "int8"
    device: str = "cuda"
    language: str = "sv"
    beam_size: int = 5
    vad_filter: bool = True
    # Whisper works on fixed 30 s windows, so this does not grow with file
    # length. It is here only to trade throughput against VRAM.
    batch_size: int = 1
    condition_on_previous_text: bool = False
    word_timestamps: bool = True
    peak_vram_mb: int = 3400  # budget assertion for this stage


@dataclass(frozen=True)
class DiarizeConfig:
    pipeline: str = "pyannote/speaker-diarization-3.1"
    device: str = "cuda"
    min_speakers: int | None = None
    max_speakers: int | None = None
    # Consecutive turns by the same speaker closer than this become one block.
    merge_gap_s: float = 1.5
    peak_vram_mb: int = 2600


@dataclass(frozen=True)
class LlmConfig:
    """Shared shape for every llama.cpp model we load."""

    model_file: str = "models/llm/Qwen3-8B-Q4_K_M.gguf"
    # Layers resident on the GPU. The rest run from system RAM. This is the
    # single knob that makes an 8B model fit in 6 GB — see docs/vram.md.
    n_gpu_layers: int = 14
    ctx_size: int = 8192
    threads: int = 8
    temperature: float = 0.25
    top_p: float = 0.9
    # KV cache quantisation. At 32k context an 8B model's fp16 KV cache is
    # ~4.6 GB on its own; q8_0 halves that at negligible quality cost.
    cache_type_k: str = "q8_0"
    cache_type_v: str = "q8_0"
    # Quantised V requires flash attention in llama.cpp. "auto" lets it pick,
    # and falls back cleanly on hardware without a fast kernel.
    flash_attn: str = "auto"
    # We build prompts by hand (see meai.llama.server) so the cached prefix is
    # under our control, which means we own the chat template too.
    #   qwen3  — ChatML plus explicit reasoning suppression
    #   chatml — plain ChatML
    #   llama3 — Llama 3.x header format
    chat_format: str = "qwen3"
    # Qwen3 ships a reasoning mode. For a correction pass it burns tokens and
    # invites rewriting; for Q&A it slows follow-ups. Off by default.
    enable_thinking: bool = False
    peak_vram_mb: int = 5200


@dataclass(frozen=True)
class CorrectConfig:
    llm: LlmConfig = field(default_factory=LlmConfig)
    # Chunking is by characters, not tokens: cheap, deterministic, and we only
    # need it to be *stable*, not optimal.
    chunk_chars: int = 3000
    overlap_chars: int = 400
    max_new_tokens: int = 2048
    write_audit_log: bool = True


@dataclass(frozen=True)
class VlmConfig:
    enabled: bool = False
    model_file: str = "models/vlm/Qwen2-VL-2B-Instruct-Q4_K_M.gguf"
    mmproj_file: str = "models/vlm/mmproj-Qwen2-VL-2B-Instruct-f16.gguf"
    n_gpu_layers: int = 99
    ctx_size: int = 4096
    peak_vram_mb: int = 3200


@dataclass(frozen=True)
class IngestConfig:
    vlm: VlmConfig = field(default_factory=VlmConfig)
    # Extensions we know how to read. Anything else is logged, not fatal.
    image_exts: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp")
    max_sheet_rows: int = 5000


@dataclass(frozen=True)
class IndexConfig:
    embed_model: str = "intfloat/multilingual-e5-base"
    # CPU on purpose: keeps stage 5 at zero VRAM and it is fast enough for a
    # corpus of this size.
    embed_device: str = "cpu"
    embed_batch_size: int = 16
    chunk_chars: int = 1200
    chunk_overlap: int = 200
    top_k: int = 6
    # e5 models are trained with these prefixes; dropping them costs real recall.
    query_prefix: str = "query: "
    passage_prefix: str = "passage: "
    peak_vram_mb: int = 0


@dataclass(frozen=True)
class ChatConfig:
    llm: LlmConfig = field(
        default_factory=lambda: LlmConfig(ctx_size=32768, temperature=0.2)
    )
    host: str = "127.0.0.1"
    port: int = 8127
    # Reuse a cached prefix instead of re-prefilling the meeting every turn.
    cache_reuse: int = 256
    keep_slot: int = 0
    max_answer_tokens: int = 1024
    startup_timeout_s: int = 600
    request_timeout_s: int = 900
    debug_retrieval: bool = False


@dataclass(frozen=True)
class Config:
    name: str = DEFAULT_PROFILE
    description: str = ""
    # The number every stage is judged against. 6 GB card, minus what Windows
    # and the desktop already hold.
    vram_budget_mb: int = 5600
    # Enforce that ceiling even on a card that has more, so the constraint is
    # tooling, not discipline.
    enforce_vram_ceiling: bool = True
    cuda_device: int = 0

    transcribe: TranscribeConfig = field(default_factory=TranscribeConfig)
    diarize: DiarizeConfig = field(default_factory=DiarizeConfig)
    correct: CorrectConfig = field(default_factory=CorrectConfig)
    ingest: IngestConfig = field(default_factory=IngestConfig)
    index: IndexConfig = field(default_factory=IndexConfig)
    chat: ChatConfig = field(default_factory=ChatConfig)

    # Filled in by the loader.
    source_path: str = ""

    # -- helpers ----------------------------------------------------------
    def resolve(self, relative: str) -> Path:
        """Resolve a config path against the repo root."""
        p = Path(relative)
        return p if p.is_absolute() else (ROOT / p)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


def _is_optional(annotation: Any) -> bool:
    return get_origin(annotation) is not None and type(None) in get_args(annotation)


def _coerce(annotation: Any, value: Any, where: str) -> Any:
    if value is None:
        return None
    if is_dataclass(annotation):
        return _build(annotation, value, where)
    origin = get_origin(annotation)
    if origin is tuple:
        return tuple(value)
    if _is_optional(annotation):
        inner = [a for a in get_args(annotation) if a is not type(None)]
        return _coerce(inner[0], value, where) if inner else value
    if annotation is float and isinstance(value, int):
        return float(value)
    return value


def _build(cls: type[T], data: dict[str, Any], where: str = "") -> T:
    if not isinstance(data, dict):
        raise TypeError(f"{where or cls.__name__}: expected a mapping, got {type(data).__name__}")
    known = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ValueError(
            f"{where or cls.__name__}: unknown config key(s) {sorted(unknown)}. "
            f"Valid keys: {sorted(known)}"
        )
    kwargs: dict[str, Any] = {}
    for key, raw in data.items():
        f = known[key]
        kwargs[key] = _coerce(f.type if not isinstance(f.type, str) else _resolve_type(cls, f.name), raw, f"{where}.{key}" if where else key)
    return cls(**kwargs)  # type: ignore[return-value]


def _resolve_type(cls: type, name: str) -> Any:
    """dataclass field types are strings under `from __future__ import annotations`."""
    import typing

    hints = typing.get_type_hints(cls)
    return hints[name]


def profile_path(name_or_path: str | os.PathLike[str] | None) -> Path:
    """Accept a profile name, a bare filename, or a full path."""
    if name_or_path is None:
        name_or_path = os.environ.get("MEAI_PROFILE", DEFAULT_PROFILE)
    p = Path(name_or_path)
    if p.suffix in (".yaml", ".yml") and p.exists():
        return p.resolve()
    candidate = PROFILES / f"{p.stem}.yaml"
    if candidate.exists():
        return candidate
    available = sorted(x.stem for x in PROFILES.glob("*.yaml"))
    raise FileNotFoundError(
        f"No profile {name_or_path!r}. Available profiles: {available or '(none found)'}"
    )


def load(name_or_path: str | os.PathLike[str] | None = None) -> Config:
    path = profile_path(name_or_path)
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    raw.pop("source_path", None)
    cfg = _build(Config, raw, where=path.stem)
    return dataclasses.replace(cfg, source_path=str(path))
