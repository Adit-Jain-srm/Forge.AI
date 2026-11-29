"""Hybrid retrieval: dense (Ollama embeddings) + BM25, fused with Reciprocal Rank Fusion."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np

from forgeai.config import Settings, get_settings
from forgeai.ingest import Chunk, Document, chunk_document
from forgeai.llm import embed
from forgeai.retrieval.bm25 import BM25
from forgeai.schemas import RetrievalConfig


@dataclass
class Hit:
    chunk: Chunk
    score: float
    dense: float
    lexical: float


def _rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return fused


class HybridIndex:
    def __init__(self, docs: list[Document], cfg: RetrievalConfig, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.cfg = cfg
        self.docs = {d.source: d for d in docs}
        self.chunks: list[Chunk] = []
        for doc in docs:
            self.chunks.extend(
                chunk_document(doc, strategy=cfg.chunk_strategy, chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap)
            )
        self.bm25 = BM25([c.text for c in self.chunks])
        self.matrix = embed([c.text for c in self.chunks], kind="document", settings=self.settings)

    @property
    def sources(self) -> list[str]:
        return sorted(self.docs)

    def search(self, query: str, top_k: int | None = None, search_type: str | None = None) -> list[Hit]:
        if not self.chunks:
            return []
        k = min(top_k or self.cfg.top_k, len(self.chunks))
        mode = search_type or self.cfg.search_type
        qv = embed([query], kind="query", settings=self.settings)[0]
        dense = self.matrix @ qv
        lexical = np.asarray(self.bm25.scores(query), dtype=np.float32)
        pool = max(k * 4, 12)
        dense_rank = [int(i) for i in np.argsort(-dense)[:pool]]
        lex_rank = [int(i) for i in np.argsort(-lexical)[:pool] if lexical[int(i)] > 0]
        if mode == "vector":
            order = dense_rank
            scores = {i: float(dense[i]) for i in order}
        elif mode == "bm25":
            order = lex_rank or dense_rank
            scores = {i: float(lexical[i]) for i in order}
        else:
            fused = _rrf([dense_rank, lex_rank])
            order = sorted(fused, key=lambda i: -fused[i])
            scores = fused
        hits = []
        for i in order:
            if mode == "vector" and dense[i] < self.cfg.min_similarity and hits:
                continue
            hits.append(Hit(chunk=self.chunks[i], score=scores[i], dense=float(dense[i]), lexical=float(lexical[i])))
            if len(hits) >= k:
                break
        return hits

    def max_similarity(self, query: str) -> float:
        if not self.chunks:
            return 0.0
        qv = embed([query], kind="query", settings=self.settings)[0]
        return float(np.max(self.matrix @ qv))


_CACHE: dict[str, HybridIndex] = {}


def _key(docs: list[Document], cfg: RetrievalConfig, settings: Settings) -> str:
    payload = {
        "docs": sorted((d.source, d.fingerprint) for d in docs),
        "chunking": [cfg.chunk_strategy, cfg.chunk_size, cfg.chunk_overlap],
        "embed": settings.embed_model,
    }
    return hashlib.sha256(json.dumps(payload).encode()).hexdigest()


def build_index(docs: list[Document], cfg: RetrievalConfig, settings: Settings | None = None) -> HybridIndex:
    """Index keyed by document fingerprints + chunking config (autoRAG-style staleness check).

    Retrieval-only parameters (top_k, search_type) don't trigger a rebuild.
    """
    s = settings or get_settings()
    key = _key(docs, cfg, s)
    cached = _CACHE.get(key)
    if cached is None:
        cached = HybridIndex(docs, cfg, s)
        _CACHE[key] = cached
    view = HybridIndex.__new__(HybridIndex)
    view.__dict__.update(cached.__dict__)
    view.cfg = cfg
    return view
