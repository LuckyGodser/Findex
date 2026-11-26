"""Core immutable data models for documents, postings, and search results."""

from __future__ import annotations

import functools
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Document:
    """A single document streamed from a corpus."""

    doc_id: int
    path: str
    title: str
    text: str


@dataclass(frozen=True, slots=True)
class DocMeta:
    """Lightweight document metadata stored inside the index."""

    doc_id: int
    path: str
    title: str
    length: int


@dataclass(frozen=True, slots=True)
class Posting:
    """An inverted-index posting entry for one term in one document."""

    doc_id: int
    tf: int
    positions: tuple[int, ...] = ()


@dataclass
class PostingPlain:
    """Non-slotted dataclass used solely for Lab 02 memory benchmarking."""

    doc_id: int
    tf: int
    positions: tuple[int, ...] = ()


@functools.total_ordering
@dataclass(frozen=True, slots=True)
class SearchResult:
    """A ranked search hit comparable by relevance score."""

    doc_id: int
    score: float
    title: str
    snippet: str = ""

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, SearchResult):
            return NotImplemented
        if self.score != other.score:
            return self.score < other.score
        return self.doc_id > other.doc_id

    def __str__(self) -> str:
        return f"[{self.doc_id}] {self.title} (score={self.score:.4f})"
