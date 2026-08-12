"""[2] Diarization — pyannote.audio, aligned onto Whisper's word timings.

pyannote clusters voice embeddings across the *whole* recording, so SPEAKER_00
means the same person at 03:00 and at 2:41:00. That is the property we want;
"the voice changed" segmentation is not good enough for a meeting transcript.

Alignment is done at word level rather than segment level: a single Whisper
segment routinely straddles a speaker change, and assigning the whole segment
to whoever spoke most of it silently attributes words to the wrong person.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from .. import paths
from ..config import Config, load as load_config
from ..paths import WORK, rel
from ..schema import Block, DiarizedTranscript, RawTranscript, Segment, display_label
from ..vram import track

OUTPUT_NAME = "diarized.json"
MARKDOWN_NAME = "transcript_diarized.md"

_TOKEN_VARS = ("HF_TOKEN", "HUGGINGFACE_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_API_TOKEN")

_TOKEN_HELP = """\
pyannote's pretrained pipeline is gated on HuggingFace, so this stage needs a token.

  1. Create a token:  https://huggingface.co/settings/tokens   (read access is enough)
  2. Accept the terms on BOTH model pages while logged in:
       https://huggingface.co/pyannote/speaker-diarization-3.1
       https://huggingface.co/pyannote/segmentation-3.0
  3. Set it for this shell:
       PowerShell:  $env:HF_TOKEN = "hf_..."
       bash:        export HF_TOKEN=hf_...

Nothing leaves your machine at inference time — the token is only used to
download the weights once, into ./models/hf/.
"""


class MissingHFToken(RuntimeError):
    pass


def hf_token() -> str | None:
    for var in _TOKEN_VARS:
        value = os.environ.get(var)
        if value and value.strip():
            return value.strip()
    return None


def require_hf_token() -> str:
    token = hf_token()
    if not token:
        raise MissingHFToken(_TOKEN_HELP)
    return token


# --------------------------------------------------------------------------
# Alignment
# --------------------------------------------------------------------------


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def assign_speakers(
    segments: list[Segment], turns: list[tuple[float, float, str]]
) -> list[Segment]:
    """Split Whisper segments on speaker boundaries.

    ``turns`` is a list of (start, end, speaker). Returns new segments, each
    attributed to exactly one speaker, in time order.
    """
    if not turns:
        return [Segment(id=s.id, start=s.start, end=s.end, text=s.text, words=s.words,
                        speaker="SPEAKER_00") for s in segments]

    def speaker_at(start: float, end: float) -> str:
        best, best_overlap = None, 0.0
        for t0, t1, spk in turns:
            ov = _overlap(start, end, t0, t1)
            if ov > best_overlap:
                best, best_overlap = spk, ov
        if best is not None:
            return best
        # No overlap at all (silence trimmed by the VAD): snap to the nearest turn.
        mid = (start + end) / 2
        return min(turns, key=lambda t: min(abs(mid - t[0]), abs(mid - t[1])))[2]

    out: list[Segment] = []
    next_id = 0
    for seg in segments:
        if not seg.words:
            out.append(
                Segment(id=next_id, start=seg.start, end=seg.end, text=seg.text,
                        words=[], speaker=speaker_at(seg.start, seg.end))
            )
            next_id += 1
            continue

        current: list = []
        current_speaker: str | None = None
        for word in seg.words:
            spk = speaker_at(word.start, word.end)
            if current_speaker is None:
                current_speaker = spk
            if spk != current_speaker and current:
                out.append(_segment_from_words(next_id, current, current_speaker))
                next_id += 1
                current, current_speaker = [], spk
            current.append(word)
        if current and current_speaker is not None:
            out.append(_segment_from_words(next_id, current, current_speaker))
            next_id += 1

    return out


def _segment_from_words(seg_id: int, words: list, speaker: str) -> Segment:
    text = "".join(w.word for w in words).strip()
    return Segment(
        id=seg_id, start=words[0].start, end=words[-1].end,
        text=text, words=list(words), speaker=speaker,
    )


def merge_blocks(
    segments: list[Segment], merge_gap_s: float = 1.5, names: dict[str, str] | None = None
) -> tuple[list[Block], list[str]]:
    """Collapse consecutive same-speaker segments into paragraphs."""
    names = names or {}
    order = [s.speaker for s in segments if s.speaker]
    speakers = list(dict.fromkeys(order))

    blocks: list[Block] = []
    for seg in segments:
        speaker = seg.speaker or "SPEAKER_00"
        text = seg.text.strip()
        if not text:
            continue
        if (
            blocks
            and blocks[-1].speaker == speaker
            and seg.start - blocks[-1].end <= merge_gap_s
        ):
            prev = blocks[-1]
            joiner = "" if prev.text.endswith(("-", "–")) else " "
            prev.text = (prev.text + joiner + text).strip()
            prev.end = seg.end
            prev.segment_ids.append(seg.id)
        else:
            blocks.append(
                Block(
                    speaker=speaker,
                    label=names.get(speaker) or display_label(speaker, order),
                    start=seg.start,
                    end=seg.end,
                    text=text,
                    segment_ids=[seg.id],
                )
            )
    return blocks, speakers


def load_speaker_names(path: Path | None = None) -> dict[str, str]:
    """Optional SPEAKER_00 -> real name mapping.

    Hook for future voice enrollment: drop a ``speaker_names.json`` next to the
    work files (``{"SPEAKER_00": "Anna"}``) and every downstream stage, citation
    and answer picks the real names up. Out of scope to *derive* automatically
    in v1; supported to supply by hand.
    """
    path = path or (WORK / "speaker_names.json")
    if not Path(path).exists():
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {str(k): str(v) for k, v in data.items()}


# --------------------------------------------------------------------------
# Stage
# --------------------------------------------------------------------------


def diarize_audio(audio: Path, cfg: Config) -> list[tuple[float, float, str]]:
    """Run pyannote and return (start, end, speaker) turns."""
    token = require_hf_token()

    import torch
    from pyannote.audio import Pipeline

    dc = cfg.diarize
    pipeline = Pipeline.from_pretrained(dc.pipeline, use_auth_token=token)
    if pipeline is None:
        raise RuntimeError(
            f"pyannote returned no pipeline for {dc.pipeline!r}. That normally means "
            "the token is valid but the model conditions have not been accepted.\n\n"
            + _TOKEN_HELP
        )
    if dc.device == "cuda" and torch.cuda.is_available():
        pipeline.to(torch.device(f"cuda:{cfg.cuda_device}"))

    kwargs = {}
    if dc.min_speakers is not None:
        kwargs["min_speakers"] = dc.min_speakers
    if dc.max_speakers is not None:
        kwargs["max_speakers"] = dc.max_speakers

    annotation = pipeline(str(audio), **kwargs)
    turns = [
        (float(turn.start), float(turn.end), str(speaker))
        for turn, _, speaker in annotation.itertracks(yield_label=True)
    ]
    turns.sort(key=lambda t: t[0])
    return turns


def run(
    raw_path: Path, cfg: Config, out: Path | None = None, audio: Path | None = None
) -> Path:
    raw = RawTranscript.load(Path(raw_path))
    audio_path = Path(audio) if audio else Path(raw.audio)
    if not audio_path.exists():
        raise FileNotFoundError(
            f"Audio referenced by the transcript is gone: {audio_path}. "
            "Pass --audio to point at it."
        )
    out = Path(out) if out else WORK / OUTPUT_NAME

    print(f"[2/6] diarize: {rel(audio_path)} -> {rel(out)}")
    print(f"      pipeline={cfg.diarize.pipeline} device={cfg.diarize.device}")

    started = time.perf_counter()
    with track(
        "diarize",
        profile=cfg.name,
        budget_mb=cfg.diarize.peak_vram_mb,
        enforce=cfg.enforce_vram_ceiling,
        device_index=cfg.cuda_device,
        torch_process=True,
    ):
        turns = diarize_audio(audio_path, cfg)
    elapsed = time.perf_counter() - started

    segments = assign_speakers(raw.segments, turns)
    blocks, speakers = merge_blocks(
        segments, cfg.diarize.merge_gap_s, load_speaker_names()
    )

    result = DiarizedTranscript(
        audio=str(audio_path),
        duration=raw.duration,
        speakers=speakers,
        blocks=blocks,
        meta={
            "pipeline": cfg.diarize.pipeline,
            "profile": cfg.name,
            "turns": len(turns),
            "merge_gap_s": cfg.diarize.merge_gap_s,
            "wall_seconds": round(elapsed, 2),
        },
    )
    result.save(out)
    (out.parent / MARKDOWN_NAME).write_text(result.as_markdown(), encoding="utf-8")

    print(
        f"      {len(speakers)} speakers, {len(turns)} turns -> {len(blocks)} blocks "
        f"in {elapsed:.0f}s"
    )
    if len(speakers) > 6:
        print(
            "      ! more than 6 speakers detected — diarization accuracy drops "
            "sharply past this point, treat labels with suspicion"
        )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 2: speaker diarization")
    ap.add_argument("raw", type=Path, nargs="?", default=WORK / "raw_transcript.json")
    ap.add_argument("--audio", type=Path, default=None)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--simulate-6gb", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.profile)
    if args.simulate_6gb:
        from ..vram import simulate_ceiling

        simulate_ceiling(cfg.vram_budget_mb, cfg.cuda_device)
    paths.ensure_dirs()
    try:
        run(args.raw, cfg, args.out, args.audio)
    except MissingHFToken as exc:
        print(f"\n{exc}", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
