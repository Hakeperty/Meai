"""Text utilities: numeric invariants, chunking, diffing, WER normalisation."""

from __future__ import annotations

import difflib
import re
import unicodedata

# Matches Swedish-style numbers: 1 000, 1.000, 12,5, 45%, 2026-03-01 pieces.
_NUMBER_RE = re.compile(r"\d+(?:[  ]\d{3})*(?:[.,]\d+)?")


def numbers_in(text: str) -> list[str]:
    """Every number in ``text``, normalised so 1 000 == 1000 and 12,5 == 12.5.

    Used as a hard invariant on the correction pass: a proofreader may not
    change a figure. If the multiset of numbers differs, the correction is
    rejected and the original line kept.
    """
    out = []
    for raw in _NUMBER_RE.findall(text):
        cleaned = raw.replace(" ", "").replace(" ", "")
        # Treat a comma as a decimal separator (Swedish), a dot as thousands
        # only when it groups exactly three digits.
        cleaned = cleaned.replace(",", ".")
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", cleaned):
            cleaned = cleaned.replace(".", "")
        if "." in cleaned:
            head, _, tail = cleaned.partition(".")
            tail = tail.rstrip("0")
            cleaned = f"{head}.{tail}" if tail else head
        out.append(cleaned.lstrip("0") or "0")
    return sorted(out)


def normalize_for_wer(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace. Keeps åäö."""
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"[^\w\såäöÅÄÖ-]", " ", text)
    text = text.replace("-", " ")
    return re.sub(r"\s+", " ", text).strip()


def word_diff(before: str, after: str) -> str:
    """Compact word-level diff, for the correction audit log."""
    a, b = before.split(), after.split()
    parts: list[str] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b).get_opcodes():
        if tag == "equal":
            continue
        old = " ".join(a[i1:i2])
        new = " ".join(b[j1:j2])
        if tag == "replace":
            parts.append(f"~~{old}~~ → **{new}**")
        elif tag == "delete":
            parts.append(f"~~{old}~~")
        elif tag == "insert":
            parts.append(f"**+{new}**")
    return "; ".join(parts)


def chunk_text(
    text: str, chunk_chars: int = 1200, overlap: int = 200
) -> list[tuple[int, str]]:
    """Split into overlapping chunks, preferring paragraph then sentence breaks.

    Returns (start_offset, chunk) so a citation can point back into the source.
    """
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_chars:
        return [(0, text)]

    chunks: list[tuple[int, str]] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + chunk_chars)
        if end < n:
            window = text[start:end]
            # Prefer a paragraph break, then a sentence end, in the last third.
            floor = int(len(window) * 0.6)
            cut = window.rfind("\n\n", floor)
            if cut == -1:
                match = None
                for match in re.finditer(r"[.!?]\s", window[floor:]):
                    pass
                cut = floor + match.end() if match else -1
            if cut > 0:
                end = start + cut
        chunk = text[start:end].strip()
        if chunk:
            chunks.append((start, chunk))
        if end >= n:
            break
        start = max(start + 1, end - overlap)
    return chunks


def estimate_tokens(text: str) -> int:
    """Rough token estimate for Swedish text, used only for pre-flight checks.

    Swedish compounds tokenise worse than English; ~3.2 chars/token is a
    reasonable conservative figure for Qwen-class BPE vocabularies.
    """
    return int(len(text) / 3.2) + 1
