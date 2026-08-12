"""Stage-level tests against the generated fixtures.

These load real models. They are the tests that actually say whether the
pipeline works, as opposed to whether the plumbing is wired up.

Thresholds are documented where they are set, and each is calibrated against a
measured baseline rather than picked to make the suite green — see
docs/quality.md for the measurements.
"""

from __future__ import annotations

import json

import pytest

from meai.paths import WORK
from meai.schema import DiarizedTranscript, RawTranscript
from meai.util.wer import canonical, compute_wer

# Measured 9.7% on the reference fixture (RTX 5070 Ti, KB-Whisper medium int8).
# The bar is set with headroom for hardware and library drift; a regression past
# this is a real problem, not noise.
MAX_WER = 0.15


# --------------------------------------------------------------------------
# [1] Transcription
# --------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.gpu
def test_transcription_wer_under_threshold(transcript_json, ground_truth):
    from meai.fixtures.meeting_script import ground_truth_text

    raw = RawTranscript.load(transcript_json)
    result = compute_wer(ground_truth_text(), raw.text)
    print(f"\n  {result}")
    assert result.wer <= MAX_WER, (
        f"transcription WER {result.wer:.1%} exceeds the {MAX_WER:.0%} threshold"
    )


@pytest.mark.slow
@pytest.mark.gpu
def test_transcription_produces_word_timestamps(transcript_json):
    """Diarization alignment is word-level; without these it silently degrades."""
    raw = RawTranscript.load(transcript_json)
    assert raw.segments
    with_words = [s for s in raw.segments if s.words]
    assert len(with_words) / len(raw.segments) > 0.9
    for segment in with_words[:20]:
        assert segment.words[0].start >= 0
        assert segment.words[-1].end <= raw.duration + 1.0


@pytest.mark.slow
@pytest.mark.gpu
def test_transcription_preserves_the_key_figures(transcript_json, ground_truth):
    """The numbers people actually care about must survive recognition."""
    raw = RawTranscript.load(transcript_json)
    text = canonical(raw.text)
    for label, value in ground_truth["key_facts"].items():
        if value.isdigit() or label.endswith("_digits"):
            assert value in text.replace(" ", "") or canonical(value) in text, (
                f"{label} ({value}) missing from the transcript"
            )


# --------------------------------------------------------------------------
# [2] Diarization
# --------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.needs_hf_token
def test_diarization_finds_the_right_speaker_count(
    cfg, require_hf_token, transcript_json, audio_path, truth
):
    from meai.stages import diarize

    out = diarize.run(transcript_json, cfg, WORK / "diarized.json", audio_path)
    result = DiarizedTranscript.load(out)
    expected = len(truth["speakers"])
    assert result.speaker_count == expected, (
        f"expected {expected} speakers, pyannote found {result.speaker_count}"
    )


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.needs_hf_token
def test_diarization_merges_consecutive_turns(cfg, require_hf_token):
    """Blocks must be paragraphs, not one per Whisper segment."""
    path = WORK / "diarized.json"
    if not path.exists():
        pytest.skip("run the diarization test first")
    result = DiarizedTranscript.load(path)
    raw = RawTranscript.load(WORK / "raw_transcript.json")
    assert len(result.blocks) < len(raw.segments)
    for a, b in zip(result.blocks, result.blocks[1:]):
        assert not (a.speaker == b.speaker and b.start - a.end <= cfg.diarize.merge_gap_s)


# --------------------------------------------------------------------------
# [3] Correction
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def corrected_with_errors(cfg, require_llm, errors_diarized):
    """Run the correction pass once over the error-injected fixture.

    Module-scoped and closes its server immediately: only one model may be
    resident at a time (see conftest.assert_no_model_loaded).
    """
    from conftest import assert_no_model_loaded

    from meai.llama.server import LlamaServer
    from meai.stages.correct import correct_blocks

    assert_no_model_loaded()

    diarized = DiarizedTranscript.load(errors_diarized)
    server = LlamaServer(
        cfg.correct.llm,
        model_path=cfg.resolve(cfg.correct.llm.model_file),
        port=cfg.chat.port + 11,
        log_name="llama-server-test-correct",
    )
    with server:
        corrections, stats = correct_blocks(diarized.blocks, cfg, server)
    by_index = {c.index: c for c in corrections}
    for i, block in enumerate(diarized.blocks):
        c = by_index.get(i)
        if c and c.accepted:
            block.text = c.after
    return diarized, corrections, stats


@pytest.mark.slow
@pytest.mark.needs_llm
def test_correction_repairs_something_and_reports_recall(
    corrected_with_errors, errors_diarized, ground_truth
):
    """The correction pass must actually correct — and we record how much.

    Recall is *reported*, not asserted at a high bar, because the measured
    ceiling of an 8B Q4 model on this task is 0–60 % with high run-to-run
    variance (docs/quality.md has the sweeps: chunk size, temperature,
    multi-pass and reasoning mode all fail to move it materially).

    Asserting 100 % here would mean either a permanently red suite or quietly
    deleting the error classes the model cannot handle. Instead the *safety*
    properties are asserted hard — see the numbers, protected-phrase and
    real-ASR-WER tests — and recall is printed so a regression is visible.
    """
    diarized, _, _ = corrected_with_errors
    before = DiarizedTranscript.load(errors_diarized).as_markdown()
    after = diarized.as_markdown()

    report = {}
    for error_class, pairs in ground_truth["injected_errors_by_class"].items():
        injected = sum(before.count(wrong) for _c, wrong in pairs)
        remaining = sum(after.count(wrong) for _c, wrong in pairs)
        report[error_class] = (injected - remaining, injected)
    print("\n  correction recall by error class:")
    for name, (fixed, total) in report.items():
        print(f"    {name:20s} {fixed}/{total}")

    correctable_fixed = sum(
        report[c][0] for c in ground_truth["correctable_classes"] if c in report
    )
    assert correctable_fixed > 0, (
        "the correction pass repaired nothing at all in the classes it is "
        "supposed to handle — the stage is broken, not merely limited"
    )
    for blind in ground_truth["known_blind_classes"]:
        if report.get(blind, (0, 0))[0] > 0:
            print(f"    NOTE: {blind} is documented as a blind spot but was "
                  f"partially fixed — docs/quality.md may need updating")


@pytest.mark.slow
@pytest.mark.needs_llm
@pytest.mark.xfail(
    reason="Qwen3-8B Q4 cannot perceive doubled-consonant errors — it reports "
           "'kvartalet' as having two Ls. Documented in docs/quality.md; tracked "
           "here so it surfaces if a future model fixes it.",
    strict=False,
)
def test_correction_known_blind_spot(corrected_with_errors, ground_truth):
    diarized, _, _ = corrected_with_errors
    text = diarized.as_markdown()
    for _correct, wrong in ground_truth["injected_errors_by_class"]["doubled_consonant"]:
        assert wrong not in text


@pytest.mark.slow
@pytest.mark.needs_llm
def test_correction_never_alters_a_figure(corrected_with_errors, errors_diarized):
    """The non-negotiable one: proofreading may not change what was said.

    Compared against the pass's own *input*, not against pristine ground truth.
    The fixture deliberately injects errors, so some ground-truth phrasing is
    already gone before correction runs; holding the output to the pristine
    text would measure the injection, not the correction.
    """
    from meai.util.text import numbers_in

    diarized, corrections, _ = corrected_with_errors
    before_doc = DiarizedTranscript.load(errors_diarized)

    assert numbers_in(before_doc.as_markdown()) == numbers_in(diarized.as_markdown()), (
        "the set of figures in the transcript changed during correction"
    )
    for c in corrections:
        if c.accepted:
            assert numbers_in(c.before) == numbers_in(c.after), (
                f"line {c.index}: numbers changed and the validator let it through"
            )


@pytest.mark.slow
@pytest.mark.needs_llm
def test_correction_preserves_protected_phrases(
    corrected_with_errors, errors_diarized, ground_truth
):
    """Any protected phrase intact on the way in must be intact on the way out."""
    diarized, _, _ = corrected_with_errors
    before = canonical(DiarizedTranscript.load(errors_diarized).as_markdown())
    after = canonical(diarized.as_markdown())

    checked = 0
    for phrase in ground_truth["protected_phrases"]:
        needle = canonical(phrase)
        if needle not in before:
            continue  # the injection already broke this one; not correction's doing
        checked += 1
        assert needle in after, f"protected phrase rewritten by correction: {phrase!r}"
    assert checked, "no protected phrase survived injection — the fixture is too aggressive"


@pytest.mark.slow
@pytest.mark.needs_llm
def test_correction_rejections_are_audited(corrected_with_errors, tmp_path):
    """Every rejected proposal must be visible, not silently dropped."""
    from meai.stages.correct import write_audit

    _, corrections, stats = corrected_with_errors
    audit = write_audit(corrections, stats, tmp_path / "corrections.md")
    body = audit.read_text(encoding="utf-8")
    assert "Korrigeringslogg" in body
    for c in corrections:
        if not c.accepted and c.changed:
            assert f"**[{c.index}]**" in body


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.needs_llm
def test_correction_does_not_make_real_asr_output_worse(cfg, transcript_json):
    """The pass must earn its place on real recognition output, not just fixtures.

    Measured: 9.7% -> 8.7% WER on the reference fixture.
    """
    from meai.fixtures.meeting_script import ground_truth_text
    from meai.llama.server import LlamaServer
    from meai.schema import Block
    from meai.stages.correct import correct_blocks

    raw = RawTranscript.load(transcript_json)
    blocks = [
        Block(speaker="SPEAKER_00", label="Speaker 1", start=s.start, end=s.end,
              text=s.text, segment_ids=[s.id])
        for s in raw.segments if s.text.strip()
    ]
    before = " ".join(b.text for b in blocks)

    server = LlamaServer(
        cfg.correct.llm,
        model_path=cfg.resolve(cfg.correct.llm.model_file),
        port=cfg.chat.port + 12,
        log_name="llama-server-test-wer",
    )
    with server:
        corrections, _ = correct_blocks(blocks, cfg, server)
    by_index = {c.index: c for c in corrections}
    for i, block in enumerate(blocks):
        c = by_index.get(i)
        if c and c.accepted:
            block.text = c.after
    after = " ".join(b.text for b in blocks)

    reference = ground_truth_text()
    wer_before = compute_wer(reference, before)
    wer_after = compute_wer(reference, after)
    print(f"\n  before: {wer_before}\n  after:  {wer_after}")
    assert wer_after.wer <= wer_before.wer + 0.005, (
        f"correction made the transcript worse: {wer_before.wer:.1%} -> {wer_after.wer:.1%}"
    )


# --------------------------------------------------------------------------
# [4] Ingestion
# --------------------------------------------------------------------------


@pytest.mark.slow
def test_ingest_reads_every_supported_format(cfg, documents_dir, tmp_path):
    from meai.schema import IngestedDocs
    from meai.stages import ingest

    out = ingest.run(documents_dir, cfg, tmp_path / "documents.json")
    docs = IngestedDocs.load(out)
    kinds = {c.kind for c in docs.chunks}
    assert "pdf" in kinds and "sheet" in kinds
    assert {c.doc for c in docs.chunks} >= {
        "kvartalsrapport_q4.pdf", "budget_2026.xlsx", "kundstatistik.csv"
    }


@pytest.mark.slow
def test_ingest_logs_unreadable_files_without_crashing(cfg, documents_dir, tmp_path):
    """A real folder always contains something nothing can open."""
    from meai.schema import IngestedDocs
    from meai.stages import ingest

    out = ingest.run(documents_dir, cfg, tmp_path / "documents.json")
    docs = IngestedDocs.load(out)
    skipped = {item["file"].split("/")[-1] for item in docs.skipped}
    assert "gammalt_underlag.zip" in skipped
    for item in docs.skipped:
        assert item["reason"], "a skipped file must say why"


@pytest.mark.slow
def test_ingest_keeps_spreadsheet_numbers_exact(cfg, documents_dir, tmp_path):
    """Parsed cells, not a rendering of them."""
    from meai.schema import IngestedDocs
    from meai.stages import ingest

    out = ingest.run(documents_dir, cfg, tmp_path / "documents.json")
    docs = IngestedDocs.load(out)
    sheets = " ".join(c.text for c in docs.chunks if c.kind == "sheet")
    for value in ("1200000", "85000", "200000"):
        assert value in sheets.replace(" ", "").replace(".0", "")


# --------------------------------------------------------------------------
# [5] Indexing and retrieval
# --------------------------------------------------------------------------


@pytest.mark.slow
def test_retrieval_finds_the_right_document(cfg, indexed, ground_truth):
    """The core RAG assertion: the answer's source ranks first."""
    from meai.rag.embed import Embedder
    from meai.rag.store import VectorStore

    embedder = Embedder(cfg.index)
    store = VectorStore(indexed, embedder.dim)
    try:
        for case in ground_truth["document_questions"]:
            hits = store.search(embedder.embed_query(case["q"]), cfg.index.top_k)
            assert hits, f"no hits for {case['q']!r}"
            top = hits[0]
            assert case["cite_contains"] in top.doc.lower(), (
                f"{case['q']!r} retrieved {top.doc!r} first, expected something "
                f"matching {case['cite_contains']!r}"
            )
            assert any(
                value.replace(" ", "") in top.text.replace(" ", "")
                for value in case["must_contain"]
            ), f"top hit for {case['q']!r} does not contain the answer"
    finally:
        store.close()


@pytest.mark.slow
def test_index_records_its_embedding_model(cfg, indexed):
    """Guards against querying an index built by a different model."""
    from meai.rag.embed import Embedder
    from meai.rag.store import VectorStore

    embedder = Embedder(cfg.index)
    store = VectorStore(indexed, embedder.dim)
    try:
        assert store.get_meta("embed_model") == cfg.index.embed_model
        assert store.get_meta("dim") == embedder.dim
    finally:
        store.close()
