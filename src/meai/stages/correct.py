"""[3] Correction pass — spelling and punctuation only.

The failure mode this stage guards against is not "the model corrects badly",
it is "the model helpfully rewrites what someone said and nobody notices".
So the LLM's output is treated as a *proposal*, and every proposed line must
survive three checks before it is accepted:

  1. structural — the line came back, with its own index
  2. numeric    — every figure in the original is still there, unchanged
  3. length     — the line was not quietly summarised or padded

A rejected proposal is not an error: the original line is kept and the reason is
written to the audit log. Leaving a typo in beats silently altering a decision.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from .. import paths, prompts
from ..config import Config, load as load_config
from ..llama.server import LlamaServer
from ..llama.template import Message, get_template
from ..paths import WORK, rel
from ..schema import Block, DiarizedTranscript, RawTranscript
from ..util.text import numbers_in, word_diff
from ..vram import track

OUTPUT_NAME = "transcript_final.md"
JSON_NAME = "transcript_final.json"
AUDIT_NAME = "corrections.md"

# Accepts "[12] Speaker 1 (00:01:02): text" and degrades to "[12] text".
_LINE_RE = re.compile(r"^\s*\[(\d+)\]\s*(.*)$")
_PREFIX_RE = re.compile(r"^[^:]{0,40}?\(\d{1,2}:\d{2}:\d{2}\)\s*:\s*")

# A proofread line should stay close to the original length. These bounds are
# deliberately loose — they catch summarising and rambling, not style.
MIN_LEN_RATIO = 0.65
MAX_LEN_RATIO = 1.6


@dataclass
class Correction:
    index: int
    before: str
    after: str
    accepted: bool
    reason: str = ""

    @property
    def changed(self) -> bool:
        return self.before.strip() != self.after.strip()


@dataclass
class CorrectionStats:
    lines: int = 0
    changed: int = 0
    rejected: int = 0
    missing: int = 0
    reasons: dict[str, int] = field(default_factory=dict)

    def reject(self, reason: str) -> None:
        self.rejected += 1
        self.reasons[reason] = self.reasons.get(reason, 0) + 1


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------


def validate(before: str, after: str) -> tuple[bool, str]:
    """Decide whether a proposed correction may replace the original."""
    after = after.strip()
    if not after:
        return False, "empty"
    if numbers_in(before) != numbers_in(after):
        return False, "numbers changed"
    if len(before.strip()) >= 25:
        ratio = len(after) / max(1, len(before.strip()))
        if ratio < MIN_LEN_RATIO:
            return False, "too short (summarised?)"
        if ratio > MAX_LEN_RATIO:
            return False, "too long (added content?)"
    return True, ""


def parse_response(text: str) -> dict[int, str]:
    """Pull ``[n] ... : text`` lines out of a model response."""
    out: dict[int, str] = {}
    for raw in text.splitlines():
        match = _LINE_RE.match(raw)
        if not match:
            continue
        idx = int(match.group(1))
        body = match.group(2)
        body = _PREFIX_RE.sub("", body)
        out[idx] = body.strip()
    return out


def render_line(index: int, block: Block) -> str:
    return f"[{index}] {block.label} ({block.stamp}): {block.text.strip()}"


def build_chunks(
    blocks: list[Block], chunk_chars: int, overlap_chars: int
) -> list[tuple[list[int], list[int]]]:
    """Group block indices into (context_indices, target_indices) chunks."""
    chunks: list[tuple[list[int], list[int]]] = []
    current: list[int] = []
    size = 0
    for i, block in enumerate(blocks):
        line_len = len(block.text) + 32
        if current and size + line_len > chunk_chars:
            context = _tail_for_overlap(chunks, blocks, overlap_chars, current)
            chunks.append((context, current))
            current, size = [], 0
        current.append(i)
        size += line_len
    if current:
        context = _tail_for_overlap(chunks, blocks, overlap_chars, current)
        chunks.append((context, current))
    return chunks


def _tail_for_overlap(
    chunks: list[tuple[list[int], list[int]]],
    blocks: list[Block],
    overlap_chars: int,
    current: list[int],
) -> list[int]:
    if not chunks:
        return []
    previous = chunks[-1][1]
    tail: list[int] = []
    size = 0
    for idx in reversed(previous):
        size += len(blocks[idx].text) + 32
        tail.insert(0, idx)
        if size >= overlap_chars:
            break
    return tail


# --------------------------------------------------------------------------
# Stage
# --------------------------------------------------------------------------


def correct_blocks(
    blocks: list[Block], cfg: Config, server: LlamaServer
) -> tuple[list[Correction], CorrectionStats]:
    cc = cfg.correct
    template = get_template(cc.llm.chat_format, cc.llm.enable_thinking)
    chunks = build_chunks(blocks, cc.chunk_chars, cc.overlap_chars)
    stats = CorrectionStats(lines=len(blocks))
    corrections: list[Correction] = []

    print(f"      {len(blocks)} blocks in {len(chunks)} chunks")

    for chunk_no, (context_idx, target_idx) in enumerate(chunks, 1):
        context_lines = [render_line(i, blocks[i]) for i in context_idx]
        target_lines = [render_line(i, blocks[i]) for i in target_idx]

        proposals = _ask(server, template, cc, context_lines, target_lines)
        missing = [i for i in target_idx if i not in proposals]
        if missing:
            # One retry with a sharper instruction before giving up on them.
            proposals_retry = _ask(
                server, template, cc, context_lines, target_lines, retry=True
            )
            proposals.update({k: v for k, v in proposals_retry.items() if k in missing})

        for i in target_idx:
            before = blocks[i].text.strip()
            if i not in proposals:
                stats.missing += 1
                corrections.append(
                    Correction(i, before, before, accepted=False, reason="no output from model")
                )
                continue
            after = proposals[i]
            ok, reason = validate(before, after)
            if ok:
                if after.strip() != before:
                    stats.changed += 1
                corrections.append(Correction(i, before, after, accepted=True))
            else:
                stats.reject(reason)
                corrections.append(Correction(i, before, after, accepted=False, reason=reason))

        print(
            f"      chunk {chunk_no}/{len(chunks)}: "
            f"{len(target_idx)} lines, {stats.changed} changed, "
            f"{stats.rejected} rejected so far",
            flush=True,
        )

    return corrections, stats


def _ask(
    server: LlamaServer,
    template,
    cc,
    context_lines: list[str],
    target_lines: list[str],
    retry: bool = False,
) -> dict[int, str]:
    system = prompts.CORRECTION_SYSTEM + (prompts.CORRECTION_RETRY_SUFFIX if retry else "")
    messages = [
        Message("system", system),
        Message("user", prompts.correction_user_prompt(target_lines, context_lines)),
    ]
    prompt = template.render(messages)
    result = server.complete(
        prompt,
        max_tokens=cc.max_new_tokens,
        temperature=cc.llm.temperature,
        stop=list(template.stop),
    )
    return parse_response(result.get("content", ""))


def write_audit(
    corrections: list[Correction], stats: CorrectionStats, path: Path
) -> Path:
    lines = [
        "# Korrigeringslogg",
        "",
        f"- rader totalt: **{stats.lines}**",
        f"- ändrade: **{stats.changed}**",
        f"- avvisade förslag: **{stats.rejected}**",
        f"- utan svar från modellen: **{stats.missing}**",
        "",
    ]
    if stats.reasons:
        lines.append("Avvisade av dessa skäl:")
        lines += [f"- {reason}: {count}" for reason, count in sorted(stats.reasons.items())]
        lines.append("")

    changed = [c for c in corrections if c.accepted and c.changed]
    lines += ["## Accepterade ändringar", ""]
    if not changed:
        lines.append("_Inga._")
    for c in changed:
        lines.append(f"**[{c.index}]** {word_diff(c.before, c.after)}")
        lines.append(f"  - före: `{c.before}`")
        lines.append(f"  - efter: `{c.after}`")
        lines.append("")

    rejected = [c for c in corrections if not c.accepted and c.changed]
    lines += ["## Avvisade förslag (originalet behölls)", ""]
    if not rejected:
        lines.append("_Inga._")
    for c in rejected:
        lines.append(f"**[{c.index}]** — {c.reason}")
        lines.append(f"  - original (behållen): `{c.before}`")
        lines.append(f"  - modellens förslag: `{c.after}`")
        lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def load_for_correction(path: Path) -> DiarizedTranscript:
    """Accept either a diarized transcript or a raw one.

    ``meai run --skip-diarize`` hands this stage stage 1's output directly, so
    it has segments and no speaker blocks. Rather than fail, treat the whole
    recording as one unlabelled speaker — correction has nothing to do with
    diarization and should not require it.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "blocks" in data:
        return DiarizedTranscript.load(Path(path))

    raw = RawTranscript.load(Path(path))
    blocks = [
        Block(
            speaker="SPEAKER_00",
            label="Talare",
            start=s.start,
            end=s.end,
            text=s.text.strip(),
            segment_ids=[s.id],
        )
        for s in raw.segments
        if s.text.strip()
    ]
    return DiarizedTranscript(
        audio=raw.audio,
        duration=raw.duration,
        speakers=["SPEAKER_00"],
        blocks=blocks,
        meta={**raw.meta, "diarized": False},
    )


def run(diarized_path: Path, cfg: Config, out: Path | None = None) -> Path:
    diarized = load_for_correction(Path(diarized_path))
    out = Path(out) if out else WORK / OUTPUT_NAME

    print(f"[3/6] correct: {rel(diarized_path)} -> {rel(out)}")

    started = time.perf_counter()
    with track(
        "correct",
        profile=cfg.name,
        budget_mb=cfg.correct.llm.peak_vram_mb,
        enforce=cfg.enforce_vram_ceiling,
        device_index=cfg.cuda_device,
    ) as tracker:
        server = LlamaServer(
            cfg.correct.llm,
            model_path=cfg.resolve(cfg.correct.llm.model_file),
            port=cfg.chat.port + 1,
            log_name="llama-server-correct",
        )
        with server:
            if server.proc:
                tracker.watch_pid(server.proc.pid)
            corrections, stats = correct_blocks(diarized.blocks, cfg, server)
    elapsed = time.perf_counter() - started

    by_index = {c.index: c for c in corrections}
    for i, block in enumerate(diarized.blocks):
        c = by_index.get(i)
        if c and c.accepted:
            block.text = c.after
    diarized.meta["corrected"] = {
        "model": Path(cfg.correct.llm.model_file).name,
        "temperature": cfg.correct.llm.temperature,
        "lines": stats.lines,
        "changed": stats.changed,
        "rejected": stats.rejected,
        "missing": stats.missing,
        "wall_seconds": round(elapsed, 2),
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(diarized.as_markdown(), encoding="utf-8")
    diarized.save(out.parent / JSON_NAME)

    if cfg.correct.write_audit_log:
        audit = write_audit(corrections, stats, out.parent / AUDIT_NAME)
        print(f"      audit log: {rel(audit)}")

    print(
        f"      {stats.changed} lines changed, {stats.rejected} proposals rejected, "
        f"{stats.missing} unanswered, in {elapsed:.0f}s"
    )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 3: LLM correction pass")
    ap.add_argument("diarized", type=Path, nargs="?", default=WORK / "diarized.json")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--simulate-6gb", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.profile)
    if args.simulate_6gb:
        from ..vram import simulate_ceiling

        simulate_ceiling(cfg.vram_budget_mb, cfg.cuda_device)
    paths.ensure_dirs()
    run(args.diarized, cfg, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
