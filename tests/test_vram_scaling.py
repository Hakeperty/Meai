"""VRAM budget and the long-recording scaling property.

Two claims are asserted here, both of which the whole design rests on:

1. **No stage exceeds the 6 GB target budget.** Measured, logged to
   ``data/logs/vram.jsonl``, and failed on — not assumed from a spec sheet.

2. **Transcription VRAM is flat in recording length.** Whisper works on fixed
   30-second windows, so a 4-hour meeting must cost what a 4-minute one costs.
   If this ever stops being true, long meetings would OOM on the target card
   and the failure would look like a mysterious crash three hours in.
"""

from __future__ import annotations

import pytest

from meai.paths import FIXTURES, WORK
from meai.schema import RawTranscript
from meai.vram import read_log


# --------------------------------------------------------------------------
# Budget
# --------------------------------------------------------------------------


@pytest.mark.gpu
def test_every_recorded_stage_fits_the_target_budget(cfg):
    """Reads what actually happened, rather than re-running the pipeline."""
    entries = read_log()
    if not entries:
        pytest.skip("no VRAM measurements yet — run the pipeline first")

    budget = cfg.vram_budget_mb
    over = [
        e for e in entries
        if e.get("profile") == cfg.name and e.get("attributed_mb", 0) > budget
    ]
    for entry in sorted(entries, key=lambda e: -e.get("attributed_mb", 0))[:8]:
        print(f"  {entry['stage']:14s} {entry['attributed_mb']:8.0f} MB  "
              f"(budget {entry['budget_mb']}, {entry['method']})")
    assert not over, "\n".join(
        f"{e['stage']} peaked at {e['attributed_mb']:.0f} MB, over the "
        f"{budget} MB target budget" for e in over
    )


@pytest.mark.gpu
def test_each_stage_respects_its_own_declared_budget(cfg):
    entries = [e for e in read_log() if e.get("profile") == cfg.name]
    if not entries:
        pytest.skip("no VRAM measurements yet")
    over = [e for e in entries if e.get("budget_mb") and e["attributed_mb"] > e["budget_mb"]]
    assert not over, "\n".join(
        f"{e['stage']}: {e['attributed_mb']:.0f} MB > declared {e['budget_mb']} MB"
        for e in over
    )


def test_profile_budgets_are_internally_consistent(cfg):
    """A per-stage budget above the card's budget is a config bug."""
    stages = {
        "transcribe": cfg.transcribe.peak_vram_mb,
        "diarize": cfg.diarize.peak_vram_mb,
        "correct": cfg.correct.llm.peak_vram_mb,
        "chat": cfg.chat.llm.peak_vram_mb,
        "index": cfg.index.peak_vram_mb,
    }
    if cfg.ingest.vlm.enabled:
        stages["ingest-vlm"] = cfg.ingest.vlm.peak_vram_mb
    if not cfg.enforce_vram_ceiling:
        pytest.skip(f"profile {cfg.name} does not enforce the ceiling")
    over = {name: mb for name, mb in stages.items() if mb > cfg.vram_budget_mb}
    assert not over, f"per-stage budgets exceed the card budget: {over}"


def test_stages_are_sequential_not_concurrent(cfg):
    """On 6 GB, two models resident at once is the failure mode.

    The orchestrator runs each stage as its own process; this checks the two
    heaviest stages could not fit together even if that ever changed.
    """
    heaviest = sorted(
        [cfg.transcribe.peak_vram_mb, cfg.diarize.peak_vram_mb,
         cfg.correct.llm.peak_vram_mb, cfg.chat.llm.peak_vram_mb],
        reverse=True,
    )[:2]
    assert sum(heaviest) > cfg.vram_budget_mb, (
        "the two heaviest stages would fit together, so this test no longer "
        "proves anything — check the sequential-loading assumption still holds"
    )


# --------------------------------------------------------------------------
# Scaling
# --------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.gpu
def test_long_audio_does_not_increase_transcription_vram(cfg, audio_path, tmp_path):
    """Concatenate the meeting several times; VRAM must not follow.

    This is the test that lets a 4-hour recording be run without fear.
    """
    from meai.fixtures.make_audio import build
    from meai.stages import transcribe

    repeat = 4
    long_audio = FIXTURES / f"meeting_sv_x{repeat}.wav"
    if not long_audio.exists():
        long_audio = build(FIXTURES, repeat=repeat)

    short = RawTranscript.load(transcribe.run(audio_path, cfg, tmp_path / "short.json"))
    short_peak = _last_peak("transcribe")

    long = RawTranscript.load(transcribe.run(long_audio, cfg, tmp_path / "long.json"))
    long_peak = _last_peak("transcribe")

    print(
        f"\n  {short.duration:6.0f}s -> {short_peak:6.0f} MB\n"
        f"  {long.duration:6.0f}s -> {long_peak:6.0f} MB"
    )
    assert long.duration > short.duration * (repeat - 0.5), "the long file is not longer"
    # Allow slack for allocator behaviour and other GPU tenants; the point is
    # that peak VRAM does not scale with duration.
    assert long_peak <= short_peak * 1.35 + 200, (
        f"transcription VRAM grew with recording length: {short_peak:.0f} MB at "
        f"{short.duration:.0f}s vs {long_peak:.0f} MB at {long.duration:.0f}s. "
        "A long meeting will OOM on the 6 GB target."
    )
    assert long_peak <= cfg.transcribe.peak_vram_mb


def _last_peak(stage: str) -> float:
    entries = [e for e in read_log() if e["stage"] == stage]
    if not entries:
        raise AssertionError(f"no VRAM measurement recorded for {stage!r}")
    return float(entries[-1]["attributed_mb"])
