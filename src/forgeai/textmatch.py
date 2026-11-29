"""Locate excerpts in documents and score character-range overlap.

Adapted from daly2211/autoretrieval `chunking_eval/utils.py` (MIT): `rigorous_document_search`
and the range helpers. Changes: rapidfuzz (with difflib fallback) instead of fuzzywuzzy, a
configurable fuzzy threshold, sliding windows instead of sentence-only candidates, and a
`span_recall` helper used by the judge.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

try:
    from rapidfuzz import fuzz as _fuzz

    def _ratio(a: str, b: str) -> float:
        return float(_fuzz.ratio(a, b))

except ImportError:  # pragma: no cover

    def _ratio(a: str, b: str) -> float:
        return SequenceMatcher(None, a, b).ratio() * 100.0


Range = tuple[int, int]


def _find_despite_whitespace(document: str, query: str) -> Range | None:
    words = re.sub(r"\s+", " ", query).strip().split()
    if not words:
        return None
    pattern = r"\s*".join(re.escape(w) for w in words)
    match = re.search(pattern, document, flags=re.IGNORECASE)
    return (match.start(), match.end()) if match else None


def find_excerpt(document: str, target: str, *, fuzzy_threshold: float = 92.0) -> Range | None:
    """Return (start, end) of `target` inside `document`, or None.

    Order: exact -> whitespace/case-insensitive -> fuzzy over sliding windows of similar length.
    """
    target = target.strip().strip('"').strip()
    if target.endswith("."):
        target = target[:-1]
    if len(target) < 8:
        return None
    idx = document.find(target)
    if idx != -1:
        return idx, idx + len(target)
    found = _find_despite_whitespace(document, target)
    if found:
        return found

    norm_target = re.sub(r"\s+", " ", target.lower())
    n = len(target)
    best_score, best_range = 0.0, None
    step = max(8, n // 6)
    for start in range(0, max(1, len(document) - n // 2), step):
        window = document[start : start + n]
        score = _ratio(norm_target, re.sub(r"\s+", " ", window.lower()))
        if score > best_score:
            best_score, best_range = score, (start, start + len(window))
    if best_range and best_score >= fuzzy_threshold - 8:
        # refine around the best window
        s0, _ = best_range
        for start in range(max(0, s0 - step), min(len(document), s0 + step)):
            window = document[start : start + n]
            score = _ratio(norm_target, re.sub(r"\s+", " ", window.lower()))
            if score > best_score:
                best_score, best_range = score, (start, start + len(window))
    if best_range and best_score >= fuzzy_threshold:
        return best_range
    return None


def sum_of_ranges(ranges: list[Range]) -> int:
    return sum(end - start for start, end in ranges)


def union_ranges(ranges: list[Range]) -> list[Range]:
    if not ranges:
        return []
    ordered = sorted(ranges)
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def intersect(a: Range, b: Range) -> Range | None:
    start, end = max(a[0], b[0]), min(a[1], b[1])
    return (start, end) if start < end else None


def span_recall(reference: list[Range], retrieved: list[Range]) -> float:
    """Fraction of reference characters covered by retrieved ranges (same document)."""
    ref = union_ranges(reference)
    total = sum_of_ranges(ref)
    if total == 0:
        return 0.0
    overlaps = [o for r in ref for c in union_ranges(retrieved) if (o := intersect(r, c))]
    return sum_of_ranges(union_ranges(overlaps)) / total


_NUM_RE = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?")


def numbers_in(text: str) -> set[str]:
    """Normalised numeric tokens: '1,180.00' -> '1180', '0.5' -> '0.5'."""
    out: set[str] = set()
    for raw in _NUM_RE.findall(text):
        value = raw.replace(",", "").lstrip("+")
        try:
            num = float(value)
        except ValueError:
            continue
        out.add(str(int(num)) if num.is_integer() else f"{num:g}")
    return out


_STOP = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "per", "any", "all",
    "will", "shall", "must", "may", "can", "not", "but", "has", "have", "had", "its", "their", "into",
    "than", "then", "also", "each", "only", "such", "upon", "within", "under", "over", "what", "which",
    "who", "when", "where", "how", "does", "did", "you", "your", "our", "they", "them", "there", "these",
    "those", "about", "after", "before", "being", "been", "more", "most", "other", "some",
}


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z][a-z0-9\-]{2,}", text.lower()) if w not in _STOP}


def fact_supported(fact: str, text: str, *, word_threshold: float = 0.6) -> bool:
    """Deterministic check that `text` states `fact`: all numbers present + most content words."""
    fact_nums = numbers_in(fact)
    if fact_nums and not fact_nums <= numbers_in(text):
        return False
    words = content_words(fact)
    if not words:
        return bool(fact_nums)
    lowered = text.lower()
    hits = sum(1 for w in words if w in lowered or (len(w) > 5 and w[:-1] in lowered))
    needed = word_threshold if not fact_nums else min(word_threshold, 0.4)
    return hits / len(words) >= needed
