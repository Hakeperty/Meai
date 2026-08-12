"""Fast tests for the logic that fails silently.

None of these load a model. They cover the code paths where a bug produces a
plausible-looking wrong transcript rather than an exception: speaker alignment,
correction validation, number invariants, and config typos.
"""

from __future__ import annotations

import pytest

from meai.config import Config, load
from meai.schema import Block, Segment, Word, display_label
from meai.stages.correct import build_chunks, parse_response, validate
from meai.stages.diarize import assign_speakers, merge_blocks
from meai.util.text import chunk_text, numbers_in, word_diff
from meai.util.wer import canonical, compute_wer, normalize_numbers


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------


def test_default_profile_is_the_constrained_one():
    cfg = load()
    assert cfg.name == "target_1660s"
    assert cfg.enforce_vram_ceiling is True
    assert cfg.vram_budget_mb <= 6144


def test_dev_profile_uses_the_same_models_as_target():
    """The dev card may be faster; it may not be a different pipeline."""
    target, dev = load("target_1660s"), load("dev_5070ti")
    assert dev.transcribe.model == target.transcribe.model
    assert dev.transcribe.compute_type == target.transcribe.compute_type
    assert dev.chat.llm.model_file == target.chat.llm.model_file
    assert dev.chat.llm.ctx_size == target.chat.llm.ctx_size
    assert dev.index.embed_model == target.index.embed_model
    # Only the offload split is allowed to differ.
    assert dev.chat.llm.n_gpu_layers >= target.chat.llm.n_gpu_layers


def test_unknown_config_key_is_rejected(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: bad\nn_gpu_layerz: 12\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown config key"):
        load(bad)


def test_config_resolves_paths_against_repo_root():
    cfg = load()
    assert cfg.resolve("models/llm/x.gguf").is_absolute()


# --------------------------------------------------------------------------
# Numbers — the invariant that protects meaning
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Budgeten är 2 400 000 kronor", ["2400000"]),
        ("12,5 procent av 1 240", ["12.5", "1240"]),
        ("inga siffror här", []),
        ("1.000 kr och 500 kr", ["1000", "500"]),
    ],
)
def test_numbers_in(text, expected):
    assert numbers_in(text) == sorted(expected)


def test_numbers_in_detects_a_changed_figure():
    before = "Totalen ligger på 2 400 000 kronor"
    after = "Totalen ligger på 2 400 00 kronor"
    assert numbers_in(before) != numbers_in(after)


@pytest.mark.parametrize(
    "spoken,written",
    [
        ("två miljoner fyrahundratusen kronor", "2 400 000 kronor"),
        ("en miljon tvåhundratusen", "1 200 000"),
        ("sjuttioåtta procent", "78 procent"),
        ("den fjortonde mars", "den 14 mars"),
        ("tolv procent", "12 procent"),
    ],
)
def test_number_words_and_digits_normalise_alike(spoken, written):
    assert canonical(spoken) == canonical(written)


def test_indefinite_article_is_not_a_number():
    """'en' means 'a' far more often than 'one'."""
    assert normalize_numbers("en dålig lansering") == "en dålig lansering"
    assert normalize_numbers("en miljon") == "1000000"


def test_wer_is_zero_for_identical_text():
    assert compute_wer("hej på dig", "hej på dig").wer == 0.0


def test_wer_counts_each_error_class():
    result = compute_wer("ett två tre fyra", "ett två fem fyra sex")
    assert result.substitutions == 1
    assert result.insertions == 1
    assert result.deletions == 0


# --------------------------------------------------------------------------
# Correction validation — the guard against helpful rewriting
# --------------------------------------------------------------------------


def test_validate_accepts_a_spelling_fix():
    ok, reason = validate("Vi diskuterade budjeten idag", "Vi diskuterade budgeten idag")
    assert ok, reason


def test_validate_rejects_a_changed_number():
    ok, reason = validate(
        "Budgeten är 2 400 000 kronor för året",
        "Budgeten är 2 500 000 kronor för året",
    )
    assert not ok and "numbers" in reason


def test_validate_rejects_a_dropped_number():
    ok, reason = validate(
        "Vi ligger tolv procent över, alltså 240 000 kronor mer än förra året",
        "Vi ligger tolv procent över förra året",
    )
    assert not ok


def test_validate_rejects_summarising():
    before = (
        "Ja alltså, om ni tittar i budgetfilen jag skickade ut i går så ligger "
        "totalen på ungefär den nivå vi pratade om förra gången, ungefär där."
    )
    ok, reason = validate(before, "Totalen är som förra gången.")
    assert not ok and "short" in reason


def test_validate_rejects_added_content():
    before = "Vi tar upp det igen nästa möte."
    after = (
        "Vi tar upp det igen nästa möte, eftersom frågan kräver mer underlag och "
        "eftersom styrgruppen vill se en fullständig konsekvensanalys först."
    )
    ok, reason = validate(before, after)
    assert not ok and "long" in reason


def test_validate_rejects_empty():
    ok, reason = validate("Något sades här", "")
    assert not ok


def test_short_lines_skip_the_length_check():
    """'Ja.' -> 'Ja!' must not trip a ratio test."""
    ok, _ = validate("Ja.", "Ja!")
    assert ok


# --------------------------------------------------------------------------
# Response parsing
# --------------------------------------------------------------------------


def test_parse_response_reads_indexed_lines():
    text = (
        "[0] Speaker 1 (00:00:00): Godmorgon allihopa.\n"
        "[1] Speaker 2 (00:01:02): Hej på er.\n"
    )
    assert parse_response(text) == {0: "Godmorgon allihopa.", 1: "Hej på er."}


def test_parse_response_survives_chatter_around_the_lines():
    text = (
        "Här är de korrigerade raderna:\n\n"
        "[4] Speaker 1 (00:00:10): Texten här.\n\n"
        "Hoppas det hjälper!\n"
    )
    assert parse_response(text) == {4: "Texten här."}


def test_parse_response_keeps_colons_inside_the_text():
    text = "[7] Speaker 3 (00:02:00): Beslut: vi flyttar lanseringen."
    assert parse_response(text)[7] == "Beslut: vi flyttar lanseringen."


def test_build_chunks_covers_every_block_exactly_once():
    blocks = [
        Block(speaker="SPEAKER_00", label="Speaker 1", start=i, end=i + 1,
              text="x" * 200, segment_ids=[i])
        for i in range(20)
    ]
    chunks = build_chunks(blocks, chunk_chars=1000, overlap_chars=200)
    covered = [i for _, targets in chunks for i in targets]
    assert covered == list(range(20))


def test_build_chunks_overlap_is_context_only():
    """Overlap lines are shown to the model but never re-emitted as targets."""
    blocks = [
        Block(speaker="SPEAKER_00", label="Speaker 1", start=i, end=i + 1,
              text="y" * 300, segment_ids=[i])
        for i in range(12)
    ]
    chunks = build_chunks(blocks, chunk_chars=1000, overlap_chars=400)
    assert len(chunks) > 1
    for context, targets in chunks:
        assert not set(context) & set(targets)


# --------------------------------------------------------------------------
# Diarization alignment
# --------------------------------------------------------------------------


def _segment(seg_id, start, end, words):
    return Segment(
        id=seg_id, start=start, end=end,
        text=" ".join(w for w, _, _ in words),
        words=[Word(word=w + " ", start=s, end=e) for w, s, e in words],
    )


def test_segment_spanning_a_speaker_change_is_split():
    """The failure this prevents: attributing someone else's words to a speaker."""
    segment = _segment(0, 0.0, 4.0, [("Hej", 0.0, 1.0), ("då", 1.0, 2.0),
                                     ("Svar", 2.5, 3.2), ("här", 3.2, 4.0)])
    turns = [(0.0, 2.2, "SPEAKER_00"), (2.3, 4.0, "SPEAKER_01")]
    out = assign_speakers([segment], turns)
    assert [s.speaker for s in out] == ["SPEAKER_00", "SPEAKER_01"]
    assert out[0].text == "Hej då"
    assert out[1].text == "Svar här"


def test_words_outside_any_turn_snap_to_the_nearest():
    segment = _segment(0, 10.0, 11.0, [("Ensam", 10.0, 11.0)])
    turns = [(0.0, 5.0, "SPEAKER_00")]
    out = assign_speakers([segment], turns)
    assert out[0].speaker == "SPEAKER_00"


def test_consecutive_same_speaker_segments_merge():
    segments = [
        Segment(id=0, start=0.0, end=2.0, text="Första delen.", speaker="SPEAKER_00"),
        Segment(id=1, start=2.4, end=4.0, text="Andra delen.", speaker="SPEAKER_00"),
        Segment(id=2, start=5.0, end=6.0, text="Ny talare.", speaker="SPEAKER_01"),
    ]
    blocks, speakers = merge_blocks(segments, merge_gap_s=1.5)
    assert len(blocks) == 2
    assert blocks[0].text == "Första delen. Andra delen."
    assert speakers == ["SPEAKER_00", "SPEAKER_01"]


def test_a_long_gap_prevents_merging():
    segments = [
        Segment(id=0, start=0.0, end=2.0, text="Före pausen.", speaker="SPEAKER_00"),
        Segment(id=1, start=30.0, end=32.0, text="Efter pausen.", speaker="SPEAKER_00"),
    ]
    blocks, _ = merge_blocks(segments, merge_gap_s=1.5)
    assert len(blocks) == 2


def test_speaker_labels_are_numbered_by_first_appearance():
    order = ["SPEAKER_02", "SPEAKER_00", "SPEAKER_01"]
    assert display_label("SPEAKER_02", order) == "Speaker 1"
    assert display_label("SPEAKER_01", order) == "Speaker 3"


def test_speaker_names_override_labels():
    segments = [Segment(id=0, start=0.0, end=1.0, text="Hej.", speaker="SPEAKER_00")]
    blocks, _ = merge_blocks(segments, names={"SPEAKER_00": "Anna"})
    assert blocks[0].label == "Anna"


# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------


def test_chunk_text_keeps_all_content():
    text = " ".join(f"Mening nummer {i}." for i in range(200))
    chunks = chunk_text(text, chunk_chars=400, overlap=80)
    assert len(chunks) > 1
    joined = " ".join(c for _, c in chunks)
    assert "Mening nummer 0." in joined and "Mening nummer 199." in joined


def test_chunk_text_short_input_is_one_chunk():
    assert len(chunk_text("kort text", 1000, 100)) == 1


def test_word_diff_shows_the_change():
    assert "budgeten" in word_diff("Vi tar budjeten nu", "Vi tar budgeten nu")
