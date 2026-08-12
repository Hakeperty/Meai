"""[6] Persistent chat — the meeting in context, the documents retrieved.

The performance decision that matters:

The whole meeting transcript is prefilled into the KV cache exactly once. Every
question afterwards appends to that cached prefix, so llama.cpp only has to
process the new tokens. On a 1660 Super, prefilling 20k tokens takes minutes;
doing it per question would make the tool unusable, and doing it once makes the
first answer slow and every later one quick.

That property is not a hope — ``Answer.prompt_tokens_processed`` reports how
many prompt tokens the server actually had to evaluate, and
``tests/test_chat_cache.py`` asserts it collapses after the first turn.

Prompt layout (see meai.llama.server for why):

    system: rules + FULL TRANSCRIPT     <- prefilled once, cached, never changes
    user:   docs for Q1 + Q1            <- appended
    assistant: A1                       <- appended
    user:   docs for Q2 + Q2            <- only this is processed on turn 2
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from .. import paths, prompts
from ..config import Config, load as load_config
from ..llama.server import LlamaServer, PrefixCache
from ..llama.template import Message, get_template
from ..paths import INDEX_DIR, LOGS, WORK, rel
from ..rag.embed import Embedder
from ..rag.store import Hit, VectorStore
from ..util.text import estimate_tokens
from ..vram import track

TRANSCRIPT_DEFAULT = WORK / "transcript_final.md"
INDEX_DEFAULT = INDEX_DIR / "documents.db"

# Leave room for the answer plus a few follow-ups before compacting history.
CTX_RESERVE_TOKENS = 2048


@dataclass
class Answer:
    question: str
    text: str
    hits: list[Hit] = field(default_factory=list)
    prompt_tokens_processed: int = 0
    prompt_tokens_cached: int = 0
    predicted_tokens: int = 0
    prompt_ms: float = 0.0
    total_s: float = 0.0
    first_token_s: float = 0.0

    @property
    def retrieved(self) -> list[str]:
        """Everything retrieval put in front of the model, used or not."""
        return [h.citation() for h in self.hits]

    @property
    def citations(self) -> list[str]:
        """Only the sources the answer actually names.

        Reporting all retrieved chunks as "citations" would make every answer
        look well-sourced, including the wrong ones. A citation counts when the
        answer names the document.
        """
        cited = []
        for hit in self.hits:
            if not _names_document(self.text, hit.doc):
                continue
            # Naming the file is not enough when the file has pages or sheets —
            # otherwise one mention of a PDF credits all four of its pages.
            if hit.page is not None and not _names_page(self.text, hit.page):
                continue
            if hit.page is None and hit.locator:
                key = hit.locator.split(",")[0].replace("blad ", "").strip()
                if key and key.lower() not in self.text.lower():
                    continue
            citation = hit.citation()
            if citation not in cited:
                cited.append(citation)
        return cited

    @property
    def cites_transcript(self) -> bool:
        """Does the answer point at a speaker in the meeting?

        Case-insensitive: the model writes "(Källa: möte, talare 1, 00:02:02)"
        as often as "(Talare 1, 00:02:02)", and both are perfectly good
        citations.
        """
        return bool(re.search(r"(talare|speaker)\s*\d", self.text, re.IGNORECASE))


def _names_document(text: str, doc: str) -> bool:
    stem = Path(doc).stem
    return doc.lower() in text.lower() or stem.lower() in text.lower()


def _names_page(text: str, page: int) -> bool:
    return bool(
        re.search(rf"\b(?:s\.?|sid\.?|sida|sidan|page)\s*{page}\b", text, re.IGNORECASE)
    )


class TranscriptTooLong(RuntimeError):
    pass


class MeetingChat:
    def __init__(
        self,
        cfg: Config,
        transcript_path: Path = TRANSCRIPT_DEFAULT,
        index_path: Path = INDEX_DEFAULT,
    ) -> None:
        self.cfg = cfg
        self.transcript_path = Path(transcript_path)
        self.index_path = Path(index_path)
        self.template = get_template(cfg.chat.llm.chat_format, cfg.chat.llm.enable_thinking)
        self.history: list[Message] = []
        self.turns = 0
        self._server: LlamaServer | None = None
        self._store: VectorStore | None = None
        self._embedder: Embedder | None = None
        self._cache: PrefixCache | None = None
        self._transcript = ""
        self._system = ""

    # -- setup ------------------------------------------------------------
    def _load_transcript(self) -> str:
        if not self.transcript_path.exists():
            raise FileNotFoundError(
                f"No transcript at {self.transcript_path}. Run stages 1-3 first "
                f"(or `meai run <audio>`)."
            )
        return self.transcript_path.read_text(encoding="utf-8").strip()

    def _build_system(self, transcript: str) -> str:
        return (
            prompts.CHAT_SYSTEM
            + "\n\n"
            + prompts.TRANSCRIPT_HEADER
            + transcript
            + prompts.TRANSCRIPT_FOOTER
        )

    def start(self) -> MeetingChat:
        self._transcript = self._load_transcript()
        self._system = self._build_system(self._transcript)

        if self.index_path.exists():
            self._embedder = Embedder(self.cfg.index)
            self._store = VectorStore(self.index_path, self._embedder.dim)
            stored_model = self._store.get_meta("embed_model")
            if stored_model and stored_model != self.cfg.index.embed_model:
                raise RuntimeError(
                    f"Index was built with {stored_model!r} but the profile says "
                    f"{self.cfg.index.embed_model!r}. Rebuild: meai index"
                )
            print(f"      index: {self._store.count()} chunks from "
                  f"{len(self._store.documents())} document(s)")
        else:
            print(f"      ! no document index at {rel(self.index_path)} — "
                  f"answering from the transcript only")

        llm = self.cfg.chat.llm
        self._server = LlamaServer(
            llm,
            model_path=self.cfg.resolve(llm.model_file),
            host=self.cfg.chat.host,
            port=self.cfg.chat.port,
            cache_reuse=self.cfg.chat.cache_reuse,
            startup_timeout_s=self.cfg.chat.startup_timeout_s,
            request_timeout_s=self.cfg.chat.request_timeout_s,
        )
        self._server.start()

        prefix = self.template.render_prefix([Message("system", self._system)])
        transcript_tokens = self._server.token_count(prefix)
        limit = llm.ctx_size - CTX_RESERVE_TOKENS - self.cfg.chat.max_answer_tokens
        if transcript_tokens > limit:
            self.stop()
            raise TranscriptTooLong(
                f"The transcript needs {transcript_tokens} tokens but the context is "
                f"{llm.ctx_size} (usable {limit} after reserving room for answers).\n\n"
                f"This meeting is too long to hold in full at this context size. Options:\n"
                f"  - raise chat.llm.ctx_size in profiles/{self.cfg.name}.yaml "
                f"(costs VRAM: roughly {_kv_mb_per_1k(llm):.0f} MB per 1k tokens at "
                f"{llm.n_gpu_layers} GPU layers)\n"
                f"  - lower chat.llm.n_gpu_layers to push more KV cache into system RAM\n"
                f"  - split the recording and index each part separately\n\n"
                f"The pipeline will not silently truncate your meeting."
            )
        print(f"      transcript: {transcript_tokens} tokens of {llm.ctx_size} context")

        self._cache = self._server.prefill(prefix)
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.stop()
            self._server = None
        if self._store is not None:
            self._store.close()
            self._store = None

    def __enter__(self) -> MeetingChat:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    # -- retrieval --------------------------------------------------------
    def retrieve(self, question: str) -> list[Hit]:
        if self._store is None or self._embedder is None or self._store.count() == 0:
            return []
        vector = self._embedder.embed_query(question)
        return self._store.search(vector, self.cfg.index.top_k)

    # -- asking -----------------------------------------------------------
    def _compact_if_needed(self, user_message: Message) -> None:
        """Drop the oldest exchanges if the next turn would overflow the context."""
        server = self._server
        assert server is not None
        llm = self.cfg.chat.llm
        budget = llm.ctx_size - self.cfg.chat.max_answer_tokens - CTX_RESERVE_TOKENS

        while True:
            messages = [Message("system", self._system), *self.history, user_message]
            rendered = self.template.render(messages)
            # Tokenising a 40k-token prompt on every turn is a wasteful round
            # trip when we are nowhere near the limit. Estimate first; only pay
            # for an exact count once the estimate says we are close.
            if estimate_tokens(rendered) < budget * 0.8:
                return
            total = server.token_count(rendered)
            if total <= budget:
                return
            if not self.history:
                raise TranscriptTooLong(
                    f"This single question needs {total} tokens, over the usable "
                    f"context of {budget}. The transcript plus retrieved documents "
                    f"do not leave room to answer.\n"
                    f"Lower index.top_k or index.chunk_chars, or raise "
                    f"chat.llm.ctx_size in profiles/{self.cfg.name}.yaml."
                )
            # Drop one full exchange (question + answer) from the front.
            dropped = self.history[:2]
            self.history = self.history[2:]
            print(
                f"      ! context full — dropped the oldest exchange "
                f"({len(dropped)} messages). The prompt cache is invalidated past "
                f"the transcript, so this answer will be slower.",
                flush=True,
            )

    def ask(self, question: str, stream: bool = True) -> Answer:
        server = self._server
        if server is None:
            raise RuntimeError("chat is not started; use `with MeetingChat(...) as chat:`")

        hits = self.retrieve(question)
        if self.cfg.chat.debug_retrieval:
            self._print_hits(hits)

        docs_block = prompts.format_doc_context([(h.citation(), h.text) for h in hits])
        user_message = Message("user", f"{docs_block}\n\nFRÅGA: {question}")
        self._compact_if_needed(user_message)

        messages = [Message("system", self._system), *self.history, user_message]
        prompt = self.template.render(messages)

        started = time.perf_counter()
        first_token_at = 0.0
        pieces: list[str] = []

        if stream:
            for piece in server.stream_complete(
                prompt,
                max_tokens=self.cfg.chat.max_answer_tokens,
                stop=list(self.template.stop),
            ):
                if not first_token_at:
                    first_token_at = time.perf_counter() - started
                pieces.append(piece)
                print(piece, end="", flush=True)
            print()
            text = "".join(pieces).strip()
            # A streamed response does not carry timings; ask the server.
            timings = _slot_timings(server)
        else:
            result = server.complete(
                prompt,
                max_tokens=self.cfg.chat.max_answer_tokens,
                stop=list(self.template.stop),
            )
            text = (result.get("content") or "").strip()
            timings = result.get("timings", {}) or {}
            first_token_at = time.perf_counter() - started

        total = time.perf_counter() - started
        self.history.append(user_message)
        self.history.append(Message("assistant", text))
        self.turns += 1

        return Answer(
            question=question,
            text=text,
            hits=hits,
            prompt_tokens_processed=int(timings.get("prompt_n", 0) or 0),
            prompt_tokens_cached=int(timings.get("cache_n", 0) or 0),
            predicted_tokens=int(timings.get("predicted_n", 0) or 0),
            prompt_ms=float(timings.get("prompt_ms", 0.0) or 0.0),
            total_s=total,
            first_token_s=first_token_at,
        )

    def _print_hits(self, hits: list[Hit]) -> None:
        print(f"      [retrieval] {len(hits)} chunk(s):")
        for i, hit in enumerate(hits, 1):
            preview = " ".join(hit.text.split())[:160]
            print(f"        {i}. {hit.citation()}  distance={hit.distance:.4f}")
            print(f"           {preview}...")

    def reset(self) -> None:
        """Forget the conversation. The transcript stays cached."""
        self.history.clear()
        self.turns = 0


def _slot_timings(server: LlamaServer) -> dict:
    try:
        r = server.client.get("/slots", timeout=10.0)
        if r.status_code != 200:
            return {}
        data = r.json()
        slots = data if isinstance(data, list) else data.get("slots", [])
        for slot in slots:
            if slot.get("id") == 0:
                return slot.get("timings", {}) or {}
        return slots[0].get("timings", {}) if slots else {}
    except Exception:
        return {}


def _kv_mb_per_1k(llm) -> float:
    """Very rough KV-cache cost, for the too-long-transcript error message."""
    bytes_per_token = 144 * 1024 / 1024  # ~144 KiB/token fp16 for an 8B GQA model
    if llm.cache_type_k.startswith("q8"):
        bytes_per_token /= 2
    fraction = min(1.0, llm.n_gpu_layers / 36)
    return bytes_per_token * fraction


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

BANNER = """
  Meeting Q&A — everything local. Commands:
    /debug      toggle retrieval debugging
    /reset      clear the conversation (transcript stays cached)
    /stats      last-answer timings
    /quit       exit
"""


def _print_stats(answer: Answer) -> None:
    print(
        f"      [{answer.total_s:.1f}s total, first token {answer.first_token_s:.1f}s, "
        f"{answer.prompt_tokens_processed} prompt tokens processed, "
        f"{answer.predicted_tokens} generated]"
    )


def run_repl(chat: MeetingChat, log_path: Path | None = None) -> None:
    print(BANNER)
    last: Answer | None = None
    log_lines: list[str] = []
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question in ("/quit", "/exit", "/q"):
            break
        if question == "/reset":
            chat.reset()
            print("      conversation cleared")
            continue
        if question == "/debug":
            chat.cfg = dataclasses.replace(
                chat.cfg,
                chat=dataclasses.replace(
                    chat.cfg.chat, debug_retrieval=not chat.cfg.chat.debug_retrieval
                ),
            )
            print(f"      retrieval debug {'on' if chat.cfg.chat.debug_retrieval else 'off'}")
            continue
        if question == "/stats":
            if last:
                _print_stats(last)
            else:
                print("      nothing asked yet")
            continue

        print()
        last = chat.ask(question)
        _print_stats(last)
        log_lines.append(f"## {question}\n\n{last.text}\n")
        if last.hits:
            log_lines.append(
                "_Källor:_ " + ", ".join(dict.fromkeys(last.citations)) + "\n"
            )

    if log_path and log_lines:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("# Chattlogg\n\n" + "\n".join(log_lines), encoding="utf-8")
        print(f"      saved {rel(log_path)}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 6: chat about the meeting")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--transcript", type=Path, default=TRANSCRIPT_DEFAULT)
    ap.add_argument("--index", type=Path, default=INDEX_DEFAULT)
    ap.add_argument("--ask", action="append", default=None,
                    help="ask one question and exit; repeatable")
    ap.add_argument("--json", action="store_true", help="machine-readable output for --ask")
    ap.add_argument("--debug-retrieval", action="store_true")
    ap.add_argument("--log", type=Path, default=LOGS / "chat.md")
    ap.add_argument("--simulate-6gb", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.profile)
    if args.debug_retrieval:
        cfg = dataclasses.replace(
            cfg, chat=dataclasses.replace(cfg.chat, debug_retrieval=True)
        )
    if args.simulate_6gb:
        from ..vram import simulate_ceiling

        simulate_ceiling(cfg.vram_budget_mb, cfg.cuda_device)
    paths.ensure_dirs()

    print(f"[6/6] chat: {rel(args.transcript)}")
    chat = MeetingChat(cfg, args.transcript, args.index)
    with track(
        "chat",
        profile=cfg.name,
        budget_mb=cfg.chat.llm.peak_vram_mb,
        enforce=False,  # a long-lived server; the budget is asserted in tests
        device_index=cfg.cuda_device,
    ) as tracker:
        try:
            chat.start()
        except TranscriptTooLong as exc:
            print(f"\n{exc}")
            return 3
        if chat._server and chat._server.proc:
            tracker.watch_pid(chat._server.proc.pid)
        try:
            if args.ask:
                results = []
                for question in args.ask:
                    print(f"\n> {question}\n")
                    answer = chat.ask(question, stream=not args.json)
                    if args.json:
                        print(answer.text)
                    _print_stats(answer)
                    results.append(
                        {
                            "question": answer.question,
                            "answer": answer.text,
                            "citations": answer.citations,
                            "retrieved": answer.retrieved,
                            "prompt_tokens_processed": answer.prompt_tokens_processed,
                            "total_s": round(answer.total_s, 2),
                        }
                    )
                if args.json:
                    print("\n" + json.dumps(results, ensure_ascii=False, indent=2))
            else:
                run_repl(chat, args.log)
        finally:
            chat.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
