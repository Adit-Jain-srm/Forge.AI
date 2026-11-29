"""Chunking strategies.

Strategy set (fixed / sentence / paragraph) adapted from SamSpectre/autoRAG `agents/rag.py` (MIT).
Changes: every chunk is an exact (start, end) span of the canonical document text, so excerpts and
retrieved chunks can be compared by character range; tables are always chunked row-wise.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from forgeai.ingest.loaders import Document


@dataclass
class Chunk:
    chunk_id: str
    source: str
    start: int
    end: int
    text: str


def _units(text: str, pattern: str) -> list[tuple[int, int]]:
    """Split into non-empty spans separated by `pattern`, keeping exact offsets."""
    spans: list[tuple[int, int]] = []
    pos = 0
    for match in re.finditer(pattern, text):
        if match.start() > pos:
            spans.append((pos, match.start()))
        pos = match.end()
    if pos < len(text):
        spans.append((pos, len(text)))
    out = []
    for start, end in spans:
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if end > start:
            out.append((start, end))
    return out


def _pack(units: list[tuple[int, int]], chunk_size: int, overlap: int) -> list[tuple[int, int]]:
    """Greedily pack consecutive units up to chunk_size chars, carrying trailing units as overlap."""
    chunks: list[tuple[int, int]] = []
    n = len(units)
    i = 0
    while i < n:
        start = units[i][0]
        j = i
        while j + 1 < n and units[j + 1][1] - start <= chunk_size:
            j += 1
        chunks.append((start, units[j][1]))
        if j == n - 1:
            break
        k = j + 1
        while k - 1 > i and units[j][1] - units[k - 1][0] <= overlap:
            k -= 1
        i = k
    return chunks


def _split_long(spans: list[tuple[int, int]], chunk_size: int, overlap: int) -> list[tuple[int, int]]:
    out = []
    for start, end in spans:
        if end - start <= chunk_size * 1.5:
            out.append((start, end))
            continue
        pos = start
        while pos < end:
            out.append((pos, min(end, pos + chunk_size)))
            if pos + chunk_size >= end:
                break
            pos += max(1, chunk_size - overlap)
    return out


def chunk_document(
    doc: Document,
    *,
    strategy: str = "paragraph",
    chunk_size: int = 700,
    chunk_overlap: int = 100,
) -> list[Chunk]:
    text = doc.text
    if doc.kind == "table":
        spans = _units(text, r"\n")
    elif strategy == "fixed":
        spans = []
        pos = 0
        while pos < len(text):
            spans.append((pos, min(len(text), pos + chunk_size)))
            if pos + chunk_size >= len(text):
                break
            pos += max(1, chunk_size - chunk_overlap)
    elif strategy == "sentence":
        units = _units(text, r"(?<=[.!?])\s+|\n{2,}")
        spans = _pack(_split_long(units, chunk_size, chunk_overlap), chunk_size, chunk_overlap)
    elif strategy == "paragraph":
        units = _units(text, r"\n\s*\n")
        if len(units) <= 1:
            units = _units(text, r"\n")
        spans = _pack(_split_long(units, chunk_size, chunk_overlap), chunk_size, chunk_overlap)
    else:
        raise ValueError(f"Unknown chunking strategy: {strategy}")

    return [
        Chunk(chunk_id=f"{doc.source}::{i}", source=doc.source, start=s, end=e, text=text[s:e])
        for i, (s, e) in enumerate(spans)
        if text[s:e].strip()
    ]
