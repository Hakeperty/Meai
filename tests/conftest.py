"""Shared fixtures and skip logic.

Tests come in two tiers:

* **fast** — pure logic, no model loads, run in seconds. These cover the parts
  most likely to break silently: validation, alignment, chunking, numbers.
* **slow / gpu / needs_llm / needs_hf_token** — real model loads against the
  generated fixtures. These are the ones that prove the pipeline works.

A slow test skips (never fails) when its prerequisite is genuinely absent —
no GGUF downloaded, no HF token — because "you have not set this up yet" and
"this is broken" deserve different colours.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from meai import paths
from meai.config import load as load_config
from meai.fixtures.meeting_script import GROUND_TRUTH
from meai.llama.server import which_llama_server
from meai.paths import FIXTURES, INDEX_DIR, WORK
from meai.stages.diarize import hf_token

AUDIO = FIXTURES / "meeting_sv.wav"
TRUTH = FIXTURES / "meeting_sv.truth.json"
REFERENCE_DIARIZED = FIXTURES / "diarized_reference.json"
ERRORS_DIARIZED = FIXTURES / "diarized_with_errors.json"
DOCUMENTS = FIXTURES / "documents"


def pytest_configure(config: pytest.Config) -> None:
    paths.ensure_dirs()


@pytest.fixture(scope="session")
def cfg():
    return load_config(os.environ.get("MEAI_PROFILE"))


@pytest.fixture(scope="session")
def ground_truth() -> dict:
    return GROUND_TRUTH


@pytest.fixture(scope="session")
def audio_path() -> Path:
    if not AUDIO.exists():
        pytest.skip(f"{AUDIO.name} missing — run `meai fixtures`")
    return AUDIO


@pytest.fixture(scope="session")
def truth() -> dict:
    if not TRUTH.exists():
        pytest.skip("ground-truth timings missing — run `meai fixtures`")
    return json.loads(TRUTH.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def documents_dir() -> Path:
    if not DOCUMENTS.exists():
        pytest.skip("test documents missing — run `meai fixtures`")
    return DOCUMENTS


@pytest.fixture(scope="session")
def reference_diarized() -> Path:
    if not REFERENCE_DIARIZED.exists():
        pytest.skip("reference diarization missing — run `meai fixtures`")
    return REFERENCE_DIARIZED


@pytest.fixture(scope="session")
def errors_diarized() -> Path:
    if not ERRORS_DIARIZED.exists():
        pytest.skip("error-injected fixture missing — run `meai fixtures`")
    return ERRORS_DIARIZED


# --- capability gates ------------------------------------------------------


@pytest.fixture(scope="session")
def require_gpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    return True


@pytest.fixture(scope="session")
def require_llm(cfg):
    if which_llama_server() is None:
        pytest.skip("llama-server missing — run `python -m meai.tools.fetch llama`")
    model = cfg.resolve(cfg.chat.llm.model_file)
    if not model.exists():
        pytest.skip(f"{model.name} missing — run `python -m meai.tools.fetch llm`")
    return True


@pytest.fixture(scope="session")
def require_hf_token():
    if not hf_token():
        pytest.skip(
            "HF_TOKEN not set — pyannote is gated. See README 'Diarization'."
        )
    return True


def assert_no_model_loaded() -> None:
    """Fail if a llama-server from this repo is already holding the GPU.

    The pipeline's central rule is that only one model is resident at a time.
    The tests must respect it too — otherwise the suite would pass on a 16 GB
    card while the 6 GB target runs out of memory.
    """
    import subprocess
    import sys

    command = (
        ["tasklist", "/FI", "IMAGENAME eq llama-server.exe", "/NH"]
        if sys.platform == "win32"
        else ["pgrep", "-a", "llama-server"]
    )
    try:
        out = subprocess.run(
            command, capture_output=True, text=True, timeout=20
        ).stdout
    except Exception:
        return  # cannot check on this platform; do not block the suite
    running = [line for line in out.splitlines() if "llama-server" in line.lower()]
    assert not running, (
        "a llama-server is already running — two models would be resident at "
        "once, which the 6 GB target cannot do:\n" + "\n".join(running)
    )


# --- shared expensive artefacts -------------------------------------------


@pytest.fixture(scope="session")
def transcript_json(cfg, audio_path, require_gpu, tmp_path_factory) -> Path:
    """Run stage 1 once for the whole session."""
    from meai.stages import transcribe

    out = WORK / "raw_transcript.json"
    if out.exists() and out.stat().st_mtime > audio_path.stat().st_mtime:
        return out
    return transcribe.run(audio_path, cfg, out)


@pytest.fixture(scope="session")
def indexed(cfg, documents_dir) -> Path:
    """Ingest + index the fixture documents once for the whole session."""
    from meai.stages import index, ingest

    docs_json = WORK / "documents.json"
    db = INDEX_DIR / "documents.db"
    if not docs_json.exists():
        ingest.run(documents_dir, cfg, docs_json)
    if not db.exists() or db.stat().st_mtime < docs_json.stat().st_mtime:
        index.run(docs_json, cfg, db)
    return db


@pytest.fixture(scope="module")
def chat_session(cfg, require_llm, reference_diarized, indexed):
    """One llama-server shared by every chat assertion in a module.

    Module scope, not session scope, on purpose. A session-scoped server would
    stay resident while other modules load their own model, putting two 8B
    models on the card at once — which passes on a 16 GB dev machine and OOMs on
    the 6 GB target. The test suite has to obey the same one-model-at-a-time
    rule as the pipeline, or it certifies something the target cannot run.
    """
    assert_no_model_loaded()
    from meai.schema import DiarizedTranscript
    from meai.stages.chat import MeetingChat

    transcript_md = WORK / "test_transcript.md"
    DiarizedTranscript.load(reference_diarized)
    transcript_md.write_text(
        DiarizedTranscript.load(reference_diarized).as_markdown(), encoding="utf-8"
    )

    chat = MeetingChat(cfg, transcript_md, indexed)
    chat.start()
    try:
        yield chat
    finally:
        chat.stop()
