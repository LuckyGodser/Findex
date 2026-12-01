"""Ranked search execution, NumPy vectorization, semantic/hybrid RRF, and snippets."""

from __future__ import annotations

import argparse
import functools
import heapq
import logging
import re
import weakref
from collections import defaultdict
from collections.abc import Iterable
from operator import itemgetter
from pathlib import Path
from typing import Literal

from findex.decorators import timed
from findex.index import Index, open_index
from findex.models import SearchResult
from findex.query import EngineMode, QuerySyntaxError, parse_query
from findex.scoring import BM25, Scorer, TfIdf, score_candidates_numpy
from findex.semantic import SemanticIndex, reciprocal_rank_fusion
from findex.tokenize import tokenize
from findex.vector_index import NumpyIndexView

log = logging.getLogger(__name__)
ScorerName = Literal["bm25", "tfidf"]
ScorerBackend = Literal["numpy", "python"]
SearchMode = Literal["keyword", "semantic", "hybrid"]

_INDEX_REGISTRY: dict[int, Index] = {}
_NUMPY_VIEW_REGISTRY: dict[int, NumpyIndexView] = {}


def _register_index(index_obj: Index) -> int:
    idx_id = id(index_obj)
    if idx_id not in _INDEX_REGISTRY:
        _INDEX_REGISTRY[idx_id] = index_obj

        def _cleanup(_ref: weakref.ReferenceType[Index], key: int = idx_id) -> None:
            _INDEX_REGISTRY.pop(key, None)
            _NUMPY_VIEW_REGISTRY.pop(key, None)
            _cached_candidate_eval.cache_clear()

        weakref.ref(index_obj, _cleanup)
    return idx_id


def get_numpy_view(index_obj: Index) -> NumpyIndexView:
    """Return cached `NumpyIndexView` for `index_obj`, building it on first access."""
    idx_id = _register_index(index_obj)
    view = _NUMPY_VIEW_REGISTRY.get(idx_id)
    if view is None:
        view = NumpyIndexView.from_index(index_obj)
        _NUMPY_VIEW_REGISTRY[idx_id] = view
    return view


@functools.lru_cache(maxsize=256)
def _cached_candidate_eval(
    index_id: int,
    query_str: str,
    engine: EngineMode,
) -> tuple[tuple[int, ...], tuple[str, ...]]:
    """Memoized boolean/phrase evaluation returning `(matching_doc_ids, positive_terms)`."""
    index_obj = _INDEX_REGISTRY[index_id]
    ast = parse_query(query_str)
    doc_ids = tuple(ast.evaluate(index_obj, engine=engine))
    terms = tuple(sorted(ast.positive_terms()))
    return doc_ids, terms


def extract_snippet(text: str, terms: Iterable[str], window: int = 80) -> str:
    """Extract a `±window` character snippet around the first match and highlight terms."""
    clean = " ".join(text.split())
    if not clean:
        return ""
    term_list = [t for t in dict.fromkeys(terms) if t]
    if not term_list:
        return clean[: window * 2]

    pattern = re.compile(
        r"(" + "|".join(re.escape(t) for t in sorted(term_list, key=len, reverse=True)) + r")",
        flags=re.IGNORECASE | re.UNICODE,
    )
    first_match = pattern.search(clean)
    if first_match is None:
        return clean[: window * 2]

    center = first_match.start()
    start = max(0, center - window)
    end = min(len(clean), first_match.end() + window)
    fragment = clean[start:end]
    highlighted = pattern.sub(r"[\1]", fragment)

    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(clean) else ""
    return f"{prefix}{highlighted}{suffix}"


def _snippet_for_doc(index: Index, doc_id: int, highlight_terms: Iterable[str]) -> str:
    meta = index.get_doc_meta(doc_id)
    snippet_source = meta.title
    doc_path = Path(meta.path.split(":")[0])
    if doc_path.is_file() and doc_path.suffix.lower() == ".txt":
        try:
            snippet_source = doc_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            snippet_source = meta.title
    return extract_snippet(snippet_source, highlight_terms, window=80)


def _keyword_search(
    index: Index,
    query: str,
    *,
    scorer: Scorer,
    k: int,
    engine: EngineMode,
    backend: ScorerBackend,
    numpy_view: NumpyIndexView | None,
) -> list[SearchResult]:
    idx_id = _register_index(index)
    before_hits = _cached_candidate_eval.cache_info().hits
    matched_ids, pos_terms = _cached_candidate_eval(idx_id, query, engine)
    after_hits = _cached_candidate_eval.cache_info().hits
    if after_hits > before_hits:
        log.debug("Cache hit for query %r (hits=%d)", query, after_hits)

    if not matched_ids:
        return []

    if backend == "numpy":
        view = numpy_view if numpy_view is not None else get_numpy_view(index)
        top_pairs = score_candidates_numpy(
            view,
            pos_terms,
            matched_ids,
            scorer=scorer,
            k=k,
        )
    else:
        matched_set = set(matched_ids)
        scores: defaultdict[int, float] = defaultdict(float)
        if pos_terms:
            for term in pos_terms:
                if term not in index:
                    continue
                for posting in index[term]:
                    if posting.doc_id in matched_set:
                        scores[posting.doc_id] += scorer.score(term, posting, index)
        else:
            for doc_id in matched_ids:
                scores[doc_id] = 1.0
        top_pairs = heapq.nlargest(k, scores.items(), key=itemgetter(1))

    results: list[SearchResult] = []
    for doc_id, score in top_pairs:
        meta = index.get_doc_meta(doc_id)
        snippet = _snippet_for_doc(index, doc_id, pos_terms)
        results.append(
            SearchResult(
                doc_id=doc_id,
                score=score,
                title=meta.title,
                snippet=snippet,
            )
        )
    return results


@timed
def search(
    index: Index,
    query: str,
    *,
    scorer: Scorer | None = None,
    k: int = 10,
    engine: EngineMode = "merge",
    backend: ScorerBackend = "numpy",
    numpy_view: NumpyIndexView | None = None,
    mode: SearchMode = "keyword",
    semantic_index: SemanticIndex | None = None,
    rrf_k: int = 60,
) -> list[SearchResult]:
    """Execute keyword, semantic, or RRF-hybrid search over `index` and return top-`k` hits."""
    active_scorer: Scorer = scorer if scorer is not None else BM25()

    if mode == "keyword":
        return _keyword_search(
            index,
            query,
            scorer=active_scorer,
            k=k,
            engine=engine,
            backend=backend,
            numpy_view=numpy_view,
        )

    if semantic_index is None:
        raise ValueError(f"Search mode {mode!r} requires a loaded SemanticIndex.")

    q_terms = tuple(tokenize(query))

    if mode == "semantic":
        if not query.strip():
            raise QuerySyntaxError("Query cannot be empty")
        sem_hits = semantic_index.search_semantic(query, k=k)
        valid_ids = set(index.all_doc_ids())
        results: list[SearchResult] = []
        for doc_id, score, best_chunk in sem_hits:
            if doc_id not in valid_ids:
                continue
            meta = index.get_doc_meta(doc_id)
            snippet = extract_snippet(best_chunk, q_terms, window=80)
            results.append(
                SearchResult(
                    doc_id=doc_id,
                    score=score,
                    title=meta.title,
                    snippet=snippet,
                )
            )
        return results

    # Hybrid mode: fuse keyword ranking + semantic ranking with Reciprocal Rank Fusion (RRF)
    pool_k = max(k * 3, 30)
    try:
        kw_hits = _keyword_search(
            index,
            query,
            scorer=active_scorer,
            k=pool_k,
            engine=engine,
            backend=backend,
            numpy_view=numpy_view,
        )
    except QuerySyntaxError:
        kw_hits = []

    sem_hits = semantic_index.search_semantic(query, k=pool_k)
    sem_chunk_map = {doc_id: chunk for doc_id, _, chunk in sem_hits}

    fused = reciprocal_rank_fusion(
        [
            [hit.doc_id for hit in kw_hits],
            [doc_id for doc_id, _, _ in sem_hits],
        ],
        rrf_k=rrf_k,
    )[:k]

    valid_ids = set(index.all_doc_ids())
    hybrid_results: list[SearchResult] = []
    for doc_id, rrf_score in fused:
        if doc_id not in valid_ids:
            continue
        meta = index.get_doc_meta(doc_id)
        if doc_id in sem_chunk_map:
            snippet = extract_snippet(sem_chunk_map[doc_id], q_terms, window=80)
        else:
            snippet = _snippet_for_doc(index, doc_id, q_terms)
        hybrid_results.append(
            SearchResult(
                doc_id=doc_id,
                score=rrf_score,
                title=meta.title,
                snippet=snippet,
            )
        )
    return hybrid_results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Search a saved inverted index.")
    parser.add_argument("index_path", type=Path, help="Path to saved index file")
    parser.add_argument("query", type=str, help="Search query")
    parser.add_argument("--k", type=int, default=10, help="Number of results to return")
    parser.add_argument("--engine", choices=["merge", "set"], default="merge")
    parser.add_argument("--scorer", choices=["bm25", "tfidf"], default="bm25")
    parser.add_argument("--backend", choices=["numpy", "python"], default="numpy")
    args = parser.parse_args(argv)

    scorer_obj: Scorer = BM25() if args.scorer == "bm25" else TfIdf()
    with open_index(args.index_path) as ix:
        hits = search(
            ix,
            args.query,
            scorer=scorer_obj,
            k=args.k,
            engine=args.engine,
            backend=args.backend,
        )
        for rank, res in enumerate(hits, start=1):
            print(f"{rank}. [{res.doc_id}] {res.title} ({res.score:.4f})")
            if res.snippet:
                print(f"   {res.snippet}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
