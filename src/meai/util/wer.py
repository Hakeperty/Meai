"""Word error rate, with Swedish number normalisation.

The fixture script spells numbers out ("två miljoner fyrahundratusen") because
that is how they are spoken, while Whisper usually writes digits ("2 400 000").
Without normalisation that difference alone would dominate the WER and the
metric would measure formatting rather than recognition.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .text import normalize_for_wer

_UNITS = {
    "noll": 0, "en": 1, "ett": 1, "två": 2, "tva": 2, "tre": 3, "fyra": 4,
    "fem": 5, "sex": 6, "sju": 7, "åtta": 8, "atta": 8, "nio": 9, "tio": 10,
    "elva": 11, "tolv": 12, "tretton": 13, "fjorton": 14, "femton": 15,
    "sexton": 16, "sjutton": 17, "arton": 18, "aderton": 18, "nitton": 19,
}
_TENS = {
    "tjugo": 20, "trettio": 30, "fyrtio": 40, "förtio": 40, "femtio": 50,
    "sextio": 60, "sjuttio": 70, "åttio": 80, "attio": 80, "nittio": 90,
}
_SCALES = {"hundra": 100, "tusen": 1000, "miljon": 1_000_000, "miljoner": 1_000_000}

# Ordinals that appear in dates — mapped to the cardinal so "den fjortonde
# mars" and "den 14 mars" compare equal.
_ORDINALS = {
    "första": 1, "andra": 2, "tredje": 3, "fjärde": 4, "femte": 5, "sjätte": 6,
    "sjunde": 7, "åttonde": 8, "nionde": 9, "tionde": 10, "elfte": 11,
    "tolfte": 12, "trettonde": 13, "fjortonde": 14, "femtonde": 15,
    "sextonde": 16, "sjuttonde": 17, "artonde": 18, "nittonde": 19,
    "tjugonde": 20, "trettionde": 30,
}

_COMPOUND_RE = re.compile(
    r"\b((?:"
    + "|".join(sorted(set(_UNITS) | set(_TENS) | set(_SCALES), key=len, reverse=True))
    + r")+)\b"
)


def _parse_number_word(word: str) -> int | None:
    """Parse a Swedish compound numeral like 'fyrahundratusen' -> 400000."""
    total = 0
    current = 0
    rest = word
    matched = False
    while rest:
        for table, is_scale in ((_SCALES, True), (_TENS, False), (_UNITS, False)):
            for name in sorted(table, key=len, reverse=True):
                if rest.startswith(name):
                    value = table[name]
                    if is_scale:
                        if value >= 1000:
                            total += (current or 1) * value
                            current = 0
                        else:
                            current = (current or 1) * value
                    else:
                        current += value
                    rest = rest[len(name):]
                    matched = True
                    break
            else:
                continue
            break
        else:
            return None
    return (total + current) if matched else None


_SCALE_WORDS = set(_SCALES)


def _token_value(token: str, next_token: str | None) -> int | None:
    """Numeric value of one token, or None if it is not a numeral.

    "en"/"ett" are only numerals when a scale word follows — otherwise they are
    the indefinite article, and turning "en dålig lansering" into "1 dålig
    lansering" is not normalisation.
    """
    if token in ("en", "ett"):
        return 1 if (next_token in _SCALE_WORDS) else None
    if token in _ORDINALS:
        return _ORDINALS[token]
    if token in _SCALES:
        return _SCALES[token]
    return _parse_number_word(token)


def _can_continue(run: list[int], value: int) -> bool:
    """Would appending ``value`` still be one Swedish numeral?

    Numerals compose in specific ways — a unit multiplies a following scale
    ("två miljoner"), a scale is followed by a smaller remainder ("miljon
    tvåhundratusen"), and a ten takes a unit ("sjuttio åtta"). Two bare units
    in a row do not: "tre fyra" is two numbers, not thirty-four, and folding
    them would quietly corrupt the text.
    """
    if not run:
        return True
    last = run[-1]
    if value >= 100:                      # a scale word
        return value > last or last >= 100
    if last >= 100:                       # remainder after a scale
        return value < last
    if 20 <= last <= 90 and 1 <= value <= 9:
        return True
    return False


def _combine(values: list[int]) -> int:
    """Fold a run of numerals: [2, 1000000, 400000] -> 2400000."""
    total = 0
    current = 0
    for value in values:
        if value >= 1000:
            total += (current or 1) * value
            current = 0
        elif value >= 100:
            current = (current or 1) * value
        else:
            current += value
    return total + current


def normalize_numbers(text: str) -> str:
    """Rewrite number words and spaced digit groups into bare digits.

    Runs of adjacent numerals are folded into one value, so "två miljoner
    fyrahundratusen" and "2 400 000" both become "2400000".
    """
    # 2 400 000 / 1 240 -> 2400000 / 1240
    text = re.sub(r"(?<=\d)[  ](?=\d{3}\b)", "", text)
    text = re.sub(r"(?<=\d)[  ](?=\d{3}[  ])", "", text)

    tokens = text.split()
    out: list[str] = []
    i = 0
    while i < len(tokens):
        run: list[int] = []
        saw_word = False
        j = i
        while j < len(tokens):
            token = tokens[j]
            nxt = tokens[j + 1] if j + 1 < len(tokens) else None
            if token.isdigit():
                value: int | None = int(token)
            else:
                value = _token_value(token, nxt)
                if value is not None:
                    saw_word = True
            if value is None or not _can_continue(run, value):
                break
            run.append(value)
            j += 1
        # A run of bare digits is already canonical; only fold when at least one
        # spelled-out numeral took part.
        if run and saw_word:
            out.append(str(_combine(run)))
            i = j
        else:
            out.append(tokens[i])
            i += 1
    return " ".join(out)


def canonical(text: str) -> str:
    return normalize_numbers(normalize_for_wer(text))


@dataclass
class WerResult:
    wer: float
    substitutions: int
    deletions: int
    insertions: int
    hits: int
    reference_words: int

    def __str__(self) -> str:
        return (
            f"WER {self.wer:.1%} "
            f"(S={self.substitutions} D={self.deletions} I={self.insertions} "
            f"over {self.reference_words} words)"
        )


def compute_wer(reference: str, hypothesis: str) -> WerResult:
    ref = canonical(reference).split()
    hyp = canonical(hypothesis).split()
    if not ref:
        raise ValueError("empty reference")

    # Levenshtein over words, O(len(ref) * len(hyp)) — fine at this scale.
    import numpy as np

    d = np.zeros((len(ref) + 1, len(hyp) + 1), dtype=np.int32)
    d[:, 0] = np.arange(len(ref) + 1)
    d[0, :] = np.arange(len(hyp) + 1)
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + cost)

    # Backtrack for the S/D/I breakdown.
    i, j = len(ref), len(hyp)
    sub = dele = ins = hits = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] == hyp[j - 1]:
                hits += 1
            else:
                sub += 1
            i, j = i - 1, j - 1
        elif j > 0 and d[i, j] == d[i, j - 1] + 1:
            ins += 1
            j -= 1
        else:
            dele += 1
            i -= 1

    return WerResult(
        wer=(sub + dele + ins) / len(ref),
        substitutions=sub, deletions=dele, insertions=ins,
        hits=hits, reference_words=len(ref),
    )
