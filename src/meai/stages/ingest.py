"""[4] Document ingestion — PDF, spreadsheets, CSV, plain text, and charts.

Order of preference for getting numbers out of a document, best first:

  1. the underlying data (a sheet, a CSV) — exact, cheap, no GPU
  2. the text layer of a PDF — exact, cheap, no GPU
  3. a vision model reading a rendered chart — approximate, slow, needs the GPU

(3) exists only for charts whose numbers appear nowhere as text. It is off by
default on the 6 GB profile because it is the most expensive thing here, and it
runs as its own process so nothing else holds VRAM while it works.

Anything unreadable is logged, never fatal. A folder of real meeting material
always has one file that something cannot open.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from .. import paths
from ..config import Config, load as load_config
from ..paths import WORK, rel
from ..schema import DocChunk, IngestedDocs
from ..vram import track

OUTPUT_NAME = "documents.json"
TEXT_DIR = "docs"

SHEET_EXTS = {".xlsx", ".xlsm", ".xls"}
CSV_EXTS = {".csv", ".tsv"}
TEXT_EXTS = {".txt", ".md", ".markdown"}
PDF_EXTS = {".pdf"}

# A PDF page with less text than this is probably a chart or a scan.
SPARSE_PAGE_CHARS = 120


def _safe_name(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix().replace("/", "__")
    except ValueError:
        return path.name


# --------------------------------------------------------------------------
# Extractors
# --------------------------------------------------------------------------


def read_pdf(path: Path, cfg: Config, vlm_pages: list[tuple[int, Path]]) -> list[DocChunk]:
    import pymupdf

    chunks: list[DocChunk] = []
    with pymupdf.open(path) as doc:
        for page_no, page in enumerate(doc, start=1):
            text = (page.get_text("text") or "").strip()
            if len(text) >= SPARSE_PAGE_CHARS:
                chunks.append(
                    DocChunk(
                        doc=path.name, source=rel(path), kind="pdf",
                        locator=f"s. {page_no}", page=page_no, text=text,
                    )
                )
                continue

            # Sparse page: keep whatever text there is, and queue the rendered
            # page for the vision model if it is enabled.
            if text:
                chunks.append(
                    DocChunk(
                        doc=path.name, source=rel(path), kind="pdf",
                        locator=f"s. {page_no}", page=page_no, text=text,
                    )
                )
            if cfg.ingest.vlm.enabled:
                render_dir = WORK / TEXT_DIR / "_pages"
                render_dir.mkdir(parents=True, exist_ok=True)
                image_path = render_dir / f"{path.stem}_p{page_no}.png"
                page.get_pixmap(dpi=150).save(str(image_path))
                vlm_pages.append((page_no, image_path))
    return chunks


def read_sheet(path: Path, cfg: Config) -> list[DocChunk]:
    """Parse the cells, not a picture of the cells."""
    import pandas as pd

    chunks: list[DocChunk] = []
    sheets = pd.read_excel(path, sheet_name=None, header=None)
    for name, frame in sheets.items():
        frame = frame.dropna(how="all").dropna(axis=1, how="all")
        if frame.empty:
            continue
        if len(frame) > cfg.ingest.max_sheet_rows:
            frame = frame.head(cfg.ingest.max_sheet_rows)
        # Tab-separated keeps numbers verbatim and is compact in the prompt.
        body = frame.to_csv(sep="\t", index=False, header=False, na_rep="")
        chunks.append(
            DocChunk(
                doc=path.name, source=rel(path), kind="sheet",
                locator=f"blad {name}", page=None,
                text=f"Kalkylblad: {name}\n{body}".strip(),
            )
        )
    return chunks


def read_csv(path: Path, cfg: Config) -> list[DocChunk]:
    import pandas as pd

    sep = "\t" if path.suffix.lower() == ".tsv" else None
    frame = pd.read_csv(path, sep=sep, engine="python", header=None, dtype=str)
    frame = frame.dropna(how="all").dropna(axis=1, how="all")
    if len(frame) > cfg.ingest.max_sheet_rows:
        frame = frame.head(cfg.ingest.max_sheet_rows)
    body = frame.to_csv(sep="\t", index=False, header=False, na_rep="")
    return [
        DocChunk(
            doc=path.name, source=rel(path), kind="sheet", locator="tabell",
            page=None, text=body.strip(),
        )
    ]


def read_text(path: Path) -> list[DocChunk]:
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return []
    return [
        DocChunk(doc=path.name, source=rel(path), kind="text", locator="", page=None, text=text)
    ]


def caption_image(path: Path, cfg: Config, locator: str = "diagram") -> DocChunk:
    from ..llama.vlm import caption

    text = caption(path, cfg.ingest.vlm, cfg.resolve)
    return DocChunk(
        doc=path.name, source=rel(path), kind="image", locator=locator,
        page=None, text=f"[Bildbeskrivning genererad av vision-modell]\n{text}",
    )


# --------------------------------------------------------------------------
# Stage
# --------------------------------------------------------------------------


def run(folder: Path, cfg: Config, out: Path | None = None) -> Path:
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"Document folder not found: {folder}")
    out = Path(out) if out else WORK / OUTPUT_NAME
    text_dir = out.parent / TEXT_DIR
    text_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in folder.rglob("*") if p.is_file())
    print(f"[4/6] ingest: {rel(folder)} ({len(files)} files) -> {rel(out)}")
    if cfg.ingest.vlm.enabled:
        print(f"      vision captioning ON ({Path(cfg.ingest.vlm.model_file).name})")

    chunks: list[DocChunk] = []
    skipped: list[dict[str, str]] = []
    # (image_path, doc_name, locator) queued for the VLM, run after the cheap
    # extractors so the GPU is touched exactly once, at the end.
    vlm_queue: list[tuple[Path, str, str]] = []
    started = time.perf_counter()

    for path in files:
        ext = path.suffix.lower()
        try:
            if ext in PDF_EXTS:
                pages: list[tuple[int, Path]] = []
                chunks += read_pdf(path, cfg, pages)
                vlm_queue += [(img, path.name, f"s. {no}, diagram") for no, img in pages]
            elif ext in SHEET_EXTS:
                chunks += read_sheet(path, cfg)
            elif ext in CSV_EXTS:
                chunks += read_csv(path, cfg)
            elif ext in TEXT_EXTS:
                chunks += read_text(path)
            elif ext in cfg.ingest.image_exts:
                if cfg.ingest.vlm.enabled:
                    vlm_queue.append((path, path.name, "diagram"))
                else:
                    skipped.append({
                        "file": rel(path),
                        "reason": "image, and vision captioning is disabled "
                                  "(set ingest.vlm.enabled: true to read it)",
                    })
            else:
                skipped.append({"file": rel(path), "reason": f"unsupported file type {ext or '(none)'}"})
        except Exception as exc:
            skipped.append({"file": rel(path), "reason": f"{type(exc).__name__}: {exc}"})
            print(f"      ! could not read {rel(path)}: {exc}")

    if vlm_queue:
        print(f"      captioning {len(vlm_queue)} image(s) with the vision model")
        with track(
            "ingest-vlm",
            profile=cfg.name,
            budget_mb=cfg.ingest.vlm.peak_vram_mb,
            enforce=cfg.enforce_vram_ceiling,
            device_index=cfg.cuda_device,
        ):
            for image_path, doc_name, locator in vlm_queue:
                try:
                    chunk = caption_image(image_path, cfg, locator)
                    chunk.doc = doc_name
                    chunks.append(chunk)
                    print(f"      ✓ {doc_name} ({locator})")
                except Exception as exc:
                    skipped.append({"file": rel(image_path), "reason": f"VLM failed: {exc}"})
                    print(f"      ! vision model failed on {rel(image_path)}: {exc}")

    for i, chunk in enumerate(chunks):
        chunk.ordinal = i

    # Human-readable dumps, one per source document.
    by_doc: dict[str, list[DocChunk]] = {}
    for chunk in chunks:
        by_doc.setdefault(chunk.doc, []).append(chunk)
    for doc, doc_chunks in by_doc.items():
        target = text_dir / f"{Path(doc).stem}.txt"
        target.write_text(
            "\n\n".join(f"--- {c.locator or 'text'} ---\n{c.text}" for c in doc_chunks),
            encoding="utf-8",
        )

    elapsed = time.perf_counter() - started
    result = IngestedDocs(
        chunks=chunks,
        skipped=skipped,
        meta={
            "folder": rel(folder),
            "profile": cfg.name,
            "files": len(files),
            "documents": len(by_doc),
            "vlm_enabled": cfg.ingest.vlm.enabled,
            "wall_seconds": round(elapsed, 2),
        },
    )
    result.save(out)

    print(
        f"      {len(chunks)} sections from {len(by_doc)} document(s); "
        f"{len(skipped)} skipped; text dumps in {rel(text_dir)}"
    )
    for item in skipped:
        print(f"      - skipped {item['file']}: {item['reason']}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 4: ingest supporting documents")
    ap.add_argument("folder", type=Path)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--vlm", dest="vlm", action="store_true", default=None,
                    help="force vision captioning on for this run")
    ap.add_argument("--no-vlm", dest="vlm", action="store_false",
                    help="force vision captioning off for this run")
    ap.add_argument("--simulate-6gb", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.profile)
    if args.vlm is not None:
        import dataclasses

        cfg = dataclasses.replace(
            cfg,
            ingest=dataclasses.replace(
                cfg.ingest, vlm=dataclasses.replace(cfg.ingest.vlm, enabled=args.vlm)
            ),
        )
    if args.simulate_6gb:
        from ..vram import simulate_ceiling

        simulate_ceiling(cfg.vram_budget_mb, cfg.cuda_device)
    paths.ensure_dirs()
    run(args.folder, cfg, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
