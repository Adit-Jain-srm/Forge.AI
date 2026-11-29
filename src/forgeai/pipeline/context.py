"""Shared state for one factory run."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from forgeai.config import Settings
from forgeai.ingest import Document
from forgeai.retrieval import HybridIndex, build_index
from forgeai.schemas import RetrievalConfig

AskFn = Callable[[str, str], str]
ReviewFn = Callable[[Path], bool]


@dataclass
class RunContext:
    brief: str
    docs: list[Document]
    out_dir: Path
    settings: Settings
    log: Callable[[str], None] = print
    ask: AskFn | None = None
    review: ReviewFn | None = None
    _index: HybridIndex | None = field(default=None, repr=False)

    @property
    def index(self) -> HybridIndex:
        """Factory-side index (default config) used for analysis, groundability and eval validation."""
        if self._index is None:
            self._index = build_index(self.docs, RetrievalConfig(top_k=4, search_type="hybrid"), self.settings)
        return self._index

    def doc(self, source: str) -> Document:
        for d in self.docs:
            if d.source == source:
                return d
        raise KeyError(source)

    @property
    def has_tables(self) -> bool:
        return any(d.kind == "table" for d in self.docs)
