"""[1] Transcription — KB-Whisper via faster-whisper / CTranslate2.

KB-Whisper is KBLab's Swedish-finetuned Whisper; on Swedish it is materially
better than stock large-v3, and `medium` at int8 fits the 6 GB target with room
to spare.

Whisper consumes fixed 30-second windows, so VRAM is flat in recording length:
a 4-hour file costs exactly what a 10-minute file costs. Do not add "headroom
for long meetings" here — see ``tests/test_scaling.py``, which asserts it.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from .. import paths
from ..config import Config, load as load_config
from ..paths import WORK, rel
from ..schema import RawTranscript, Segment, Word
from ..vram import track

OUTPUT_NAME = "raw_transcript.json"


def run(audio: Path, cfg: Config, out: Path | None = None) -> Path:
    audio = Path(audio)
    if not audio.exists():
        raise FileNotFoundError(f"Audio file not found: {audio}")
    out = Path(out) if out else WORK / OUTPUT_NAME

    # CTranslate2 needs cuBLAS/cuDNN DLLs registered before the first CUDA call.
    paths.ensure_cuda_dlls()

    from faster_whisper import WhisperModel

    tc = cfg.transcribe
    print(f"[1/6] transcribe: {rel(audio)} -> {rel(out)}")
    print(f"      model={tc.model} compute_type={tc.compute_type} device={tc.device}")

    with track(
        "transcribe",
        profile=cfg.name,
        budget_mb=tc.peak_vram_mb,
        enforce=cfg.enforce_vram_ceiling,
        device_index=cfg.cuda_device,
    ):
        started = time.perf_counter()
        model = WhisperModel(
            tc.model,
            device=tc.device,
            device_index=cfg.cuda_device,
            compute_type=tc.compute_type,
            download_root=str(paths.HF_CACHE / "hub"),
        )
        segments_iter, info = model.transcribe(
            str(audio),
            language=tc.language,
            beam_size=tc.beam_size,
            vad_filter=tc.vad_filter,
            word_timestamps=tc.word_timestamps,
            condition_on_previous_text=tc.condition_on_previous_text,
        )

        segments: list[Segment] = []
        # faster-whisper streams lazily; consuming the generator is the work.
        for i, seg in enumerate(segments_iter):
            words = [
                Word(
                    word=w.word,
                    start=float(w.start),
                    end=float(w.end),
                    probability=float(getattr(w, "probability", 1.0) or 1.0),
                )
                for w in (seg.words or [])
            ]
            segments.append(
                Segment(
                    id=i,
                    start=float(seg.start),
                    end=float(seg.end),
                    text=seg.text.strip(),
                    words=words,
                )
            )
            if i and i % 25 == 0:
                print(f"      ... {i} segments, {seg.end:.0f}s of audio", flush=True)

        elapsed = time.perf_counter() - started
        duration = float(getattr(info, "duration", 0.0) or (segments[-1].end if segments else 0.0))

        transcript = RawTranscript(
            audio=str(audio),
            model=tc.model,
            language=str(getattr(info, "language", tc.language)),
            duration=duration,
            segments=segments,
            meta={
                "compute_type": tc.compute_type,
                "beam_size": tc.beam_size,
                "vad_filter": tc.vad_filter,
                "profile": cfg.name,
                "wall_seconds": round(elapsed, 2),
                "realtime_factor": round(duration / elapsed, 2) if elapsed else None,
            },
        )

        # Free the model before the tracker takes its final reading. The real
        # release happens at process exit; this just helps the numbers.
        del model

    transcript.save(out)
    rtf = transcript.meta.get("realtime_factor")
    print(
        f"      {len(segments)} segments, {duration:.0f}s audio in {elapsed:.0f}s"
        + (f" ({rtf}x realtime)" if rtf else "")
    )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 1: transcribe Swedish audio")
    ap.add_argument("audio", type=Path)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--simulate-6gb", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.profile)
    if args.simulate_6gb:
        from ..vram import simulate_ceiling

        simulate_ceiling(cfg.vram_budget_mb, cfg.cuda_device)
    paths.ensure_dirs()
    run(args.audio, cfg, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
