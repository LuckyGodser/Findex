"""Ranking protocols and TF-IDF / Okapi BM25 scoring implementations."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from findex.index import Index
from findex.models import Posting


@runtime_checkable
class Scorer(Protocol):
    """Structural protocol for relevance scoring functions."""

    def score(self, term: str, posting: Posting, index: Index) -> float:
        """Compute relevance contribution of `term` in `posting` given `index`."""
        ...


@dataclass(frozen=True, slots=True)
class TfIdf:
    """Log-scaled TF-IDF scorer."""

    def score(self, term: str, posting: Posting, index: Index) -> float:
        if posting.tf <= 0 or index.num_docs == 0:
            return 0.0
        df = index.df(term)
        if df <= 0:
            return 0.0
        tf_weight = 1.0 + math.log(posting.tf)
        idf_weight = math.log((index.num_docs + 1.0) / (df + 1.0)) + 1.0
        return tf_weight * idf_weight

    def __call__(self, term: str, posting: Posting, index: Index) -> float:
        return self.score(term, posting, index)


@dataclass(frozen=True, slots=True)
class BM25:
    """Okapi BM25 scorer with term-frequency saturation and document-length normalization."""

    k1: float = 1.5
    b: float = 0.75

    def score(self, term: str, posting: Posting, index: Index) -> float:
        if posting.tf <= 0 or index.num_docs == 0:
            return 0.0
        df = index.df(term)
        if df <= 0:
            return 0.0

        n = index.num_docs
        idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))

        avgdl = index.avg_doc_length or 1.0
        dl = index.doc_length(posting.doc_id)
        tf = posting.tf

        denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
        tf_norm = (tf * (self.k1 + 1.0)) / denom
        return idf * tf_norm

    def __call__(self, term: str, posting: Posting, index: Index) -> float:
        return self.score(term, posting, index)
