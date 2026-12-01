"""Ranking protocols, scalar scorers (Lab 03), and vectorized NumPy scorers (Lab 08)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from findex.index import Index
from findex.models import Posting
from findex.vector_index import NumpyIndexView


@runtime_checkable
class Scorer(Protocol):
    """Structural protocol for scalar relevance scoring functions."""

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


def score_candidates_numpy(
    view: NumpyIndexView,
    terms: Sequence[str],
    matched_doc_ids: Sequence[int],
    *,
    scorer: Scorer,
    k: int,
) -> list[tuple[int, float]]:
    """Score candidate documents with NumPy ufuncs/fancy indexing and `np.argpartition` top-k."""
    if not matched_doc_ids or k <= 0 or view.num_docs == 0:
        return []

    n = view.num_docs
    scores: NDArray[np.float64] = np.zeros(n, dtype=np.float64)

    if not terms:
        for doc_id in matched_doc_ids:
            dense_idx = view.doc_id_to_dense.get(doc_id)
            if dense_idx is not None:
                scores[dense_idx] = 1.0
    elif isinstance(scorer, BM25):
        k1 = scorer.k1
        b = scorer.b
        avgdl = view.avg_doc_length or 1.0
        for term in terms:
            d_ids = view.term_doc_ids.get(term)
            tfs = view.term_tfs.get(term)
            if d_ids is None or tfs is None or d_ids.shape[0] == 0:
                continue
            df = int(d_ids.shape[0])
            idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            tfs_f = tfs.astype(np.float64)
            norm = k1 * (1.0 - b + b * (view.doc_lengths[d_ids] / avgdl))
            scores[d_ids] += idf * (tfs_f * (k1 + 1.0)) / (tfs_f + norm)
    elif isinstance(scorer, TfIdf):
        for term in terms:
            d_ids = view.term_doc_ids.get(term)
            tfs = view.term_tfs.get(term)
            if d_ids is None or tfs is None or d_ids.shape[0] == 0:
                continue
            df = int(d_ids.shape[0])
            idf_weight = math.log((n + 1.0) / (df + 1.0)) + 1.0
            tf_weight = 1.0 + np.log(tfs.astype(np.float64))
            scores[d_ids] += tf_weight * idf_weight
    else:
        raise TypeError(f"Unsupported vectorized scorer type: {type(scorer)!r}")

    cand_dense = np.fromiter(
        (view.doc_id_to_dense[did] for did in matched_doc_ids),
        dtype=np.int32,
        count=len(matched_doc_ids),
    )
    cand_scores = scores[cand_dense]
    cand_doc_ids = view.dense_to_doc_id[cand_dense]
    num_cands = int(cand_dense.shape[0])
    top_k = min(k, num_cands)

    # Break score ties deterministically by ascending `doc_id` before `np.argpartition`.
    tie_epsilon = 1e-12 / max(1, int(cand_doc_ids.max()) + 1)
    sort_key = -cand_scores + cand_doc_ids.astype(np.float64) * tie_epsilon

    if top_k < num_cands:
        part_idx = np.argpartition(sort_key, top_k - 1)[:top_k]
        sub_scores = cand_scores[part_idx]
        sub_docs = cand_doc_ids[part_idx]
        order = np.lexsort((sub_docs, -sub_scores))
        chosen_docs = sub_docs[order]
        chosen_scores = sub_scores[order]
    else:
        order = np.lexsort((cand_doc_ids, -cand_scores))
        chosen_docs = cand_doc_ids[order]
        chosen_scores = cand_scores[order]

    return [
        (int(doc_id), float(sc))
        for doc_id, sc in zip(chosen_docs.tolist(), chosen_scores.tolist(), strict=True)
    ]
