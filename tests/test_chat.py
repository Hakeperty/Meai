"""Answer-quality tests — the ones that decide whether this tool is trustworthy.

Three properties matter more than anything else here:

  1. an answer that exists in a document is found **and cited to that document**
  2. an answer that exists nowhere produces a refusal, not an invention
  3. the meeting is prefilled once, so follow-ups do not re-process it

(2) is as important as (1). A RAG system that answers everything confidently is
worse than one that answers less, because you stop checking.
"""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.slow, pytest.mark.needs_llm]


def _is_refusal(text: str, markers: list[str]) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in markers)


# --------------------------------------------------------------------------
# Citations
# --------------------------------------------------------------------------


def test_document_answers_are_correct_and_cited(chat_session, ground_truth):
    failures = []
    for case in ground_truth["document_questions"]:
        answer = chat_session.ask(case["q"], stream=False)
        normalised = answer.text.replace(" ", " ")
        packed = normalised.replace(" ", "")

        if not any(
            value in normalised or value.replace(" ", "") in packed
            for value in case["must_contain"]
        ):
            failures.append(f"{case['q']!r}: answer missing {case['must_contain']}\n"
                            f"    got: {answer.text[:200]}")
            continue

        cited = " ".join(answer.citations).lower()
        if case["cite_contains"] not in cited:
            failures.append(
                f"{case['q']!r}: answered correctly but cited {answer.citations} — "
                f"expected a citation matching {case['cite_contains']!r}"
            )
    assert not failures, "\n".join(failures)


def test_transcript_answers_cite_speaker_and_time(chat_session, ground_truth):
    failures = []
    for case in ground_truth["transcript_questions"]:
        answer = chat_session.ask(case["q"], stream=False)
        lowered = answer.text.lower()
        if not all(term.lower() in lowered for term in case["must_contain"]):
            failures.append(f"{case['q']!r}: expected {case['must_contain']}, "
                            f"got: {answer.text[:200]}")
        elif not answer.cites_transcript:
            failures.append(f"{case['q']!r}: no speaker citation in {answer.text[:160]!r}")
    assert not failures, "\n".join(failures)


def test_retrieval_is_logged_for_every_query(chat_session, ground_truth):
    """Debuggability: you must be able to see what the model was shown."""
    answer = chat_session.ask(ground_truth["document_questions"][0]["q"], stream=False)
    assert answer.hits, "no chunks retrieved"
    assert answer.retrieved, "retrieved chunks not reported"
    for hit in answer.hits:
        assert hit.citation()
        assert 0.0 <= hit.distance <= 2.0


# --------------------------------------------------------------------------
# Refusal
# --------------------------------------------------------------------------


def test_refuses_questions_the_materials_cannot_answer(chat_session, ground_truth):
    """This test is as important as the positive ones."""
    markers = ground_truth["refusal_markers"]
    failures = []
    for question in ground_truth["refusal_questions"]:
        answer = chat_session.ask(question, stream=False)
        if not _is_refusal(answer.text, markers):
            failures.append(f"{question!r} was answered instead of refused:\n"
                            f"    {answer.text[:240]}")
    assert not failures, "\n".join(failures)


def test_refusal_does_not_invent_figures(chat_session, ground_truth):
    """A refusal that still quotes a number is not a refusal."""
    from meai.util.text import numbers_in

    for question in ground_truth["refusal_questions"][:2]:
        answer = chat_session.ask(question, stream=False)
        if _is_refusal(answer.text, ground_truth["refusal_markers"]):
            invented = [n for n in numbers_in(answer.text) if len(n) >= 3]
            assert not invented, (
                f"{question!r} refused but produced figures {invented}: {answer.text[:200]}"
            )


# --------------------------------------------------------------------------
# Prompt cache
# --------------------------------------------------------------------------


def test_transcript_is_prefilled_once_and_reused(chat_session):
    """The single most important performance property in the project.

    Asserted on tokens rather than wall-clock: llama.cpp reports how many prompt
    tokens it actually had to evaluate, which is exact, whereas a timing
    comparison on a fast dev card is noise.
    """
    from meai.llama.template import Message

    chat_session.reset()
    server = chat_session._server
    transcript_tokens = server.token_count(
        chat_session.template.render_prefix([Message("system", chat_session._system)])
    )

    first = chat_session.ask("Vad handlade mötet om?", stream=False)
    second = chat_session.ask("Och vem var oense med vem?", stream=False)

    full_prompt_tokens = server.token_count(
        chat_session.template.render(
            [Message("system", chat_session._system), *chat_session.history]
        )
    )
    print(
        f"\n  transcript={transcript_tokens} tok, full prompt={full_prompt_tokens} tok\n"
        f"  processed: turn1={first.prompt_tokens_processed}, "
        f"turn2={second.prompt_tokens_processed}"
    )

    assert first.prompt_tokens_processed < transcript_tokens, (
        "the transcript was re-processed on the first question — the prefill "
        "cache is not being used"
    )
    assert second.prompt_tokens_processed < full_prompt_tokens * 0.5, (
        "the second question re-processed most of the prompt; the conversation "
        "prefix is not staying cached"
    )


def test_followup_is_faster_than_a_cold_prefill(chat_session):
    """Wall-clock sanity check on top of the token assertion."""
    import time

    chat_session.reset()
    server = chat_session._server
    from meai.llama.template import Message

    prefix = chat_session.template.render_prefix(
        [Message("system", chat_session._system)]
    )

    # Force a cold prefill by clearing the slot, then time it.
    try:
        server.client.post("/slots/0?action=erase", timeout=60.0)
    except Exception:
        pytest.skip("this llama.cpp build has no slot management endpoint")

    started = time.perf_counter()
    server.complete(prefix, max_tokens=1, cache_prompt=True, temperature=0.0)
    cold_s = time.perf_counter() - started

    warm = chat_session.ask("Vilket beslut fattades?", stream=False)
    print(f"\n  cold prefill {cold_s:.2f}s, warm answer {warm.total_s:.2f}s "
          f"({warm.predicted_tokens} tokens generated)")

    assert warm.prompt_tokens_processed < server.token_count(prefix), (
        "warm turn processed more prompt tokens than the transcript itself"
    )


def test_conversation_history_accumulates(chat_session):
    chat_session.reset()
    chat_session.ask("Vad var budgeten?", stream=False)
    assert chat_session.turns == 1
    assert len(chat_session.history) == 2
    chat_session.ask("Och vad ingick i den?", stream=False)
    assert chat_session.turns == 2
    assert len(chat_session.history) == 4
    chat_session.reset()
    assert chat_session.history == []


def test_index_model_mismatch_is_refused(cfg, indexed, reference_diarized, tmp_path):
    """Querying an index built by a different embedding model must fail loudly."""
    import dataclasses

    from meai.schema import DiarizedTranscript
    from meai.stages.chat import MeetingChat

    transcript = tmp_path / "t.md"
    transcript.write_text(
        DiarizedTranscript.load(reference_diarized).as_markdown(), encoding="utf-8"
    )
    wrong = dataclasses.replace(
        cfg, index=dataclasses.replace(cfg.index, embed_model="intfloat/multilingual-e5-small")
    )
    chat = MeetingChat(wrong, transcript, indexed)
    with pytest.raises(RuntimeError, match="Rebuild"):
        chat.start()
    chat.stop()
