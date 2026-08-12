"""Synthesise the test meeting audio with piper.

Only two Swedish piper voices exist (``nst`` and ``lisa``), and the fixture
needs three speakers. The third is derived by resampling one voice, which
lowers its pitch and slows it slightly — enough for pyannote to cluster it
separately, which is the property the diarization test actually depends on.

Output:
    data/fixtures/meeting_sv.wav            16 kHz mono
    data/fixtures/meeting_sv.truth.json     per-utterance speaker + timing
    data/fixtures/meeting_sv.reference.md   the reference transcript
"""

from __future__ import annotations

import argparse
import io
import json
import wave
from pathlib import Path

import numpy as np

from ..paths import FIXTURES, PIPER_VOICES, rel
from .meeting_script import SCRIPT, VOICES

TARGET_RATE = 16_000          # what ASR and diarization both want
PAUSE_SAME_SPEAKER = 0.35     # seconds
PAUSE_SPEAKER_CHANGE = 0.65
LEAD_IN = 0.5

AUDIO_NAME = "meeting_sv.wav"
TRUTH_NAME = "meeting_sv.truth.json"
REFERENCE_NAME = "meeting_sv.reference.md"

_VOICE_HINT = f"""\
Swedish piper voices not found in {rel(PIPER_VOICES)}.

    python -m meai.tools.fetch voices
"""


def _load_voice(name: str):
    from piper import PiperVoice

    model = PIPER_VOICES / f"sv_SE-{name}-medium.onnx"
    if not model.exists():
        raise FileNotFoundError(_VOICE_HINT)
    return PiperVoice.load(str(model))


def _synth(voice, text: str) -> tuple[np.ndarray, int]:
    """Render one utterance to a float32 mono array."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        voice.synthesize_wav(text, wav)
    buffer.seek(0)
    with wave.open(buffer, "rb") as wav:
        rate = wav.getframerate()
        channels = wav.getnchannels()
        frames = wav.readframes(wav.getnframes())
    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio, rate


def resample(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate or audio.size == 0:
        return audio
    n_out = int(round(audio.size * dst_rate / src_rate))
    x_old = np.linspace(0.0, 1.0, audio.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def shift_voice(audio: np.ndarray, factor: float) -> np.ndarray:
    """Stretch the waveform: pitch drops and pace slows for factor < 1."""
    if factor == 1.0 or audio.size == 0:
        return audio
    n_out = int(round(audio.size / factor))
    x_old = np.arange(audio.size, dtype=np.float64)
    x_new = np.linspace(0.0, audio.size - 1, n_out)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def build(out_dir: Path = FIXTURES, repeat: int = 1) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    voices: dict[str, object] = {}
    for speaker, (voice_name, _factor) in VOICES.items():
        if voice_name not in voices:
            voices[voice_name] = _load_voice(voice_name)

    pieces: list[np.ndarray] = [np.zeros(int(TARGET_RATE * LEAD_IN), dtype=np.float32)]
    truth: list[dict] = []
    cursor = LEAD_IN
    previous_speaker: str | None = None

    print(f"synthesising {len(SCRIPT)} utterances ({len(VOICES)} speakers)")
    for i, utterance in enumerate(SCRIPT):
        voice_name, factor = VOICES[utterance.speaker]
        audio, rate = _synth(voices[voice_name], utterance.text)
        audio = shift_voice(audio, factor)
        audio = resample(audio, rate, TARGET_RATE)

        if previous_speaker is not None:
            gap = (
                PAUSE_SPEAKER_CHANGE
                if utterance.speaker != previous_speaker
                else PAUSE_SAME_SPEAKER
            )
            pieces.append(np.zeros(int(TARGET_RATE * gap), dtype=np.float32))
            cursor += gap

        start = cursor
        pieces.append(audio)
        cursor += audio.size / TARGET_RATE
        truth.append(
            {
                "index": i,
                "speaker": utterance.speaker,
                "text": utterance.text,
                "start": round(start, 3),
                "end": round(cursor, 3),
            }
        )
        previous_speaker = utterance.speaker
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(SCRIPT)} ({cursor:.0f}s)")

    pieces.append(np.zeros(int(TARGET_RATE * 0.5), dtype=np.float32))
    single = np.concatenate(pieces)

    if repeat > 1:
        # Used by the scaling test: a longer file must not cost more VRAM.
        single = np.tile(single, repeat)

    peak = float(np.max(np.abs(single))) or 1.0
    single = (single / peak) * 0.89

    audio_path = out_dir / AUDIO_NAME
    if repeat > 1:
        audio_path = out_dir / f"meeting_sv_x{repeat}.wav"
    _write_wav(audio_path, single, TARGET_RATE)

    if repeat == 1:
        (out_dir / TRUTH_NAME).write_text(
            json.dumps(
                {
                    "audio": audio_path.name,
                    "sample_rate": TARGET_RATE,
                    "duration": round(single.size / TARGET_RATE, 2),
                    "speakers": sorted({u["speaker"] for u in truth}),
                    "utterances": truth,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        reference = ["# Facit — mötestranskript", ""]
        for u in truth:
            stamp = f"{int(u['start']) // 3600:02d}:{int(u['start']) % 3600 // 60:02d}:{int(u['start']) % 60:02d}"
            reference.append(f"**{u['speaker']}** [{stamp}]: {u['text']}\n")
        (out_dir / REFERENCE_NAME).write_text("\n".join(reference), encoding="utf-8")

    print(
        f"wrote {rel(audio_path)} — {single.size / TARGET_RATE:.0f}s, "
        f"{single.size * 2 / 1024 / 1024:.1f} MB"
    )
    return audio_path


def _write_wav(path: Path, audio: np.ndarray, rate: int) -> None:
    pcm = np.clip(audio, -1.0, 1.0)
    pcm = (pcm * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm.tobytes())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate the synthetic Swedish meeting audio")
    ap.add_argument("--out", type=Path, default=FIXTURES)
    ap.add_argument("--repeat", type=int, default=1,
                    help="concatenate the meeting N times (VRAM scaling test)")
    args = ap.parse_args(argv)
    build(args.out, args.repeat)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
