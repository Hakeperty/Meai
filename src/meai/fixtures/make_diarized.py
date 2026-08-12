"""Build a diarized transcript directly from the ground truth.

Two reasons this exists:

1. pyannote is gated behind a HuggingFace token. Without one, stage 2 cannot
   run — but stages 3, 5 and 6 have nothing to do with diarization and should
   still be testable. This produces the file stage 2 would have produced.

2. Even with a token, testing the correction pass on real ASR output measures
   ASR quality as much as correction quality. Feeding stage 3 a known-perfect
   transcript with *known* injected errors isolates what is actually under test.

    python -m meai.fixtures.make_diarized                # clean reference
    python -m meai.fixtures.make_diarized --inject-errors  # for stage 3
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from ..paths import FIXTURES, rel
from ..schema import Block, DiarizedTranscript, display_label
from .make_audio import TRUTH_NAME
from .meeting_script import GROUND_TRUTH

CLEAN_NAME = "diarized_reference.json"
DIRTY_NAME = "diarized_with_errors.json"


def all_injections() -> list[tuple[str, str]]:
    return [
        pair
        for pairs in GROUND_TRUTH["injected_errors_by_class"].values()
        for pair in pairs
    ]


def inject_errors(text: str) -> tuple[str, int]:
    """Introduce the known misspellings the correction pass must repair."""
    count = 0
    for correct, wrong in all_injections():
        pattern = re.compile(rf"\b{re.escape(correct)}\b", re.IGNORECASE)
        text, n = pattern.subn(wrong, text)
        count += n
    return text, count


def build(
    truth_path: Path | None = None, out: Path | None = None, with_errors: bool = False
) -> Path:
    truth_path = Path(truth_path or FIXTURES / TRUTH_NAME)
    if not truth_path.exists():
        raise FileNotFoundError(
            f"{rel(truth_path)} not found — run `python -m meai.fixtures.make_audio` first"
        )
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    out = Path(out or FIXTURES / (DIRTY_NAME if with_errors else CLEAN_NAME))

    # Ground truth speakers are names; the pipeline works in SPEAKER_NN labels.
    order: list[str] = []
    for utterance in truth["utterances"]:
        if utterance["speaker"] not in order:
            order.append(utterance["speaker"])
    canonical = {name: f"SPEAKER_{i:02d}" for i, name in enumerate(order)}

    blocks: list[Block] = []
    injected = 0
    for utterance in truth["utterances"]:
        text = utterance["text"]
        if with_errors:
            text, n = inject_errors(text)
            injected += n
        speaker = canonical[utterance["speaker"]]
        if blocks and blocks[-1].speaker == speaker:
            blocks[-1].text = f"{blocks[-1].text} {text}".strip()
            blocks[-1].end = utterance["end"]
            blocks[-1].segment_ids.append(utterance["index"])
            continue
        blocks.append(
            Block(
                speaker=speaker,
                label=display_label(speaker, list(canonical.values())),
                start=utterance["start"],
                end=utterance["end"],
                text=text,
                segment_ids=[utterance["index"]],
            )
        )

    result = DiarizedTranscript(
        audio=str(FIXTURES / truth["audio"]),
        duration=truth["duration"],
        speakers=list(canonical.values()),
        blocks=blocks,
        meta={
            "source": "ground truth fixture, not pyannote",
            "speaker_names": {v: k for k, v in canonical.items()},
            "injected_errors": injected if with_errors else 0,
        },
    )
    result.save(out)
    markdown = out.with_suffix(".md")
    markdown.write_text(result.as_markdown(), encoding="utf-8")
    print(
        f"wrote {rel(out)} — {len(blocks)} blocks, {len(canonical)} speakers"
        + (f", {injected} errors injected" if with_errors else "")
    )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build a diarized transcript from ground truth")
    ap.add_argument("--truth", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--inject-errors", action="store_true")
    args = ap.parse_args(argv)
    build(args.truth, args.out, args.inject_errors)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
