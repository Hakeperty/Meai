"""Data contracts passed between stages.

Every stage reads JSON from the previous one and writes JSON for the next.
No shared process, no pickles — a stage can be re-run in isolation, and you can
open any intermediate file and read it.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable


def _ts(seconds: float) -> str:
    """Seconds -> HH:MM:SS, the form used in citations."""
    seconds = max(0.0, float(seconds))
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


timestamp = _ts


@dataclass
class Word:
    word: str
    start: float
    end: float
    probability: float = 1.0


@dataclass
class Segment:
    id: int
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)
    # Filled in by stage 2.
    speaker: str | None = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class RawTranscript:
    audio: str
    model: str
    language: str
    duration: float
    segments: list[Segment] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return " ".join(s.text.strip() for s in self.segments if s.text.strip())

    # -- io ---------------------------------------------------------------
    def save(self, path: Path) -> Path:
        return _dump(self, path)

    @classmethod
    def load(cls, path: Path) -> RawTranscript:
        data = _read(path)
        data["segments"] = [
            Segment(
                id=s["id"], start=s["start"], end=s["end"], text=s["text"],
                words=[Word(**w) for w in s.get("words", [])],
                speaker=s.get("speaker"),
            )
            for s in data.get("segments", [])
        ]
        return cls(**data)


@dataclass
class Block:
    """One speaker's uninterrupted turn, after merging consecutive segments."""

    speaker: str          # canonical label, e.g. "SPEAKER_00"
    label: str            # display label, e.g. "Speaker 1"
    start: float
    end: float
    text: str
    segment_ids: list[int] = field(default_factory=list)

    @property
    def stamp(self) -> str:
        return _ts(self.start)

    def as_markdown(self) -> str:
        return f"**{self.label}** [{self.stamp}]: {self.text.strip()}"


@dataclass
class DiarizedTranscript:
    audio: str
    duration: float
    speakers: list[str] = field(default_factory=list)
    blocks: list[Block] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def speaker_count(self) -> int:
        return len(self.speakers)

    def as_markdown(self, title: str = "Mötestranskript") -> str:
        lines = [f"# {title}", ""]
        lines += [b.as_markdown() + "\n" for b in self.blocks]
        return "\n".join(lines).rstrip() + "\n"

    def save(self, path: Path) -> Path:
        return _dump(self, path)

    @classmethod
    def load(cls, path: Path) -> DiarizedTranscript:
        data = _read(path)
        data["blocks"] = [Block(**b) for b in data.get("blocks", [])]
        return cls(**data)


@dataclass
class DocChunk:
    """A retrievable unit of an attached document, with its citation anchor."""

    doc: str              # display name, e.g. "budget_2026.pdf"
    source: str           # path relative to the repo root
    kind: str             # pdf | sheet | image | text
    locator: str          # "s. 3", "blad Budget!A1:D20", "diagram"
    page: int | None
    text: str
    ordinal: int = 0

    def citation(self) -> str:
        return f"{self.doc} ({self.locator})" if self.locator else self.doc


@dataclass
class IngestedDocs:
    chunks: list[DocChunk] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def save(self, path: Path) -> Path:
        return _dump(self, path)

    @classmethod
    def load(cls, path: Path) -> IngestedDocs:
        data = _read(path)
        data["chunks"] = [DocChunk(**c) for c in data.get("chunks", [])]
        return cls(**data)


# --------------------------------------------------------------------------


def _dump(obj: Any, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(asdict(obj), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    tmp.replace(path)
    return path


def _read(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def display_label(speaker: str, order: Iterable[str]) -> str:
    """SPEAKER_00 -> "Speaker 1", numbered by first appearance."""
    ordered = list(dict.fromkeys(order))
    try:
        return f"Speaker {ordered.index(speaker) + 1}"
    except ValueError:
        return speaker
