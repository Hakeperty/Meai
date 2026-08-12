"""[5] Indexing — embed the document chunks into a local vector store.

Only the *documents* are indexed. The meeting transcript is not: it goes into
the model's context in full at chat time. Retrieving a meeting piecemeal gives
you keyword-matched fragments and loses exactly the nuance you wanted when you
recorded it.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from .. import paths
from ..config import Config, load as load_config
from ..paths import INDEX_DIR, WORK, rel
from ..rag.embed import Embedder
from ..rag.store import VectorStore
from ..schema import IngestedDocs
from ..util.text import chunk_text
from ..vram import track

DB_NAME = "documents.db"


def build_records(docs: IngestedDocs, cfg: Config) -> list[dict]:
    """Split each extracted section into retrieval-sized chunks."""
    records: list[dict] = []
    for section in docs.chunks:
        pieces = chunk_text(section.text, cfg.index.chunk_chars, cfg.index.chunk_overlap)
        multi = len(pieces) > 1
        for n, (_offset, piece) in enumerate(pieces, start=1):
            locator = section.locator
            if multi:
                locator = f"{locator}, del {n}/{len(pieces)}" if locator else f"del {n}/{len(pieces)}"
            records.append(
                {
                    "doc": section.doc,
                    "source": section.source,
                    "kind": section.kind,
                    "locator": locator,
                    "page": section.page,
                    "ordinal": len(records),
                    "text": piece,
                }
            )
    return records


def run(docs_path: Path, cfg: Config, out: Path | None = None) -> Path:
    docs = IngestedDocs.load(Path(docs_path))
    out = Path(out) if out else INDEX_DIR / DB_NAME

    print(f"[5/6] index: {rel(docs_path)} -> {rel(out)}")
    print(f"      model={cfg.index.embed_model} device={cfg.index.embed_device}")

    started = time.perf_counter()
    with track(
        "index",
        profile=cfg.name,
        budget_mb=cfg.index.peak_vram_mb,
        # Embedding on CPU should cost no VRAM at all; if it does, the config
        # says one thing and the code does another.
        enforce=False,
        device_index=cfg.cuda_device,
    ):
        embedder = Embedder(cfg.index)
        records = build_records(docs, cfg)
        if not records:
            print("      ! no document text to index — every answer will come from "
                  "the transcript alone")
        vectors = embedder.embed_passages([r["text"] for r in records])

        if out.exists():
            out.unlink()  # cheap to rebuild; stale chunks are a correctness bug
        store = VectorStore(out, embedder.dim)
        store.reset()
        store.add(records, vectors)
        store.set_meta(
            embed_model=cfg.index.embed_model,
            dim=embedder.dim,
            chunk_chars=cfg.index.chunk_chars,
            chunk_overlap=cfg.index.chunk_overlap,
            query_prefix=cfg.index.query_prefix,
            passage_prefix=cfg.index.passage_prefix,
            documents=sorted({r["doc"] for r in records}),
            source=rel(docs_path),
            profile=cfg.name,
        )
        count = store.count()
        store.close()

    elapsed = time.perf_counter() - started
    print(f"      {count} chunks from {len(set(r['doc'] for r in records))} document(s) "
          f"in {elapsed:.1f}s -> {rel(out)}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 5: embed and index documents")
    ap.add_argument("documents", type=Path, nargs="?", default=WORK / "documents.json")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--simulate-6gb", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.profile)
    if args.simulate_6gb:
        from ..vram import simulate_ceiling

        simulate_ceiling(cfg.vram_budget_mb, cfg.cuda_device)
    paths.ensure_dirs()
    run(args.documents, cfg, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
