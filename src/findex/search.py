"""Ranked search execution, query caching, and highlighted snippet extraction."""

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
from findex.query import EngineMode, parse_query
from findex.scoring import BM25, Scorer, TfIdf

log = logging.getLogger(__name__)
ScorerName = Literal["bm25", "tfidf"]

_INDEX_REGISTRY: dict[int, Index] = {}


def _register_index(index_obj: Index) -> int:
    idx_id = id(index_obj)
    if idx_id not in _INDEX_REGISTRY:
        _INDEX_REGISTRY[idx_id] = index_obj

        def _cleanup(_ref: weakref.ReferenceType[Index], key: int = idx_id) -> None:
            _INDEX_REGISTRY.pop(key, None)
            _cached_candidate_eval.cache_clear()

        weakref.ref(index_obj, _cleanup)
    return idx_id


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


@timed
def search(
    index: Index,
    query: str,
    *,
    scorer: Scorer | None = None,
    k: int = 10,
    engine: EngineMode = "merge",
) -> list[SearchResult]:
    """Execute a ranked search over `index` and return the top-`k` SearchResult items."""
    active_scorer: Scorer = scorer if scorer is not None else BM25()

    idx_id = _register_index(index)
    before_hits = _cached_candidate_eval.cache_info().hits
    matched_ids, pos_terms = _cached_candidate_eval(idx_id, query, engine)
    after_hits = _cached_candidate_eval.cache_info().hits
    if after_hits > before_hits:
        log.debug("Cache hit for query %r (hits=%d)", query, after_hits)

    if not matched_ids:
        return []

    matched_set = set(matched_ids)
    scores: defaultdict[int, float] = defaultdict(float)

    if pos_terms:
        for term in pos_terms:
            if term not in index:
                continue
            for posting in index[term]:
                if posting.doc_id in matched_set:
                    scores[posting.doc_id] += active_scorer.score(term, posting, index)
    else:
        for doc_id in matched_ids:
            scores[doc_id] = 1.0

    top_pairs = heapq.nlargest(k, scores.items(), key=itemgetter(1))
    results: list[SearchResult] = []
    for doc_id, score in top_pairs:
        meta = index.get_doc_meta(doc_id)
        snippet_source = meta.title
        doc_path = Path(meta.path.split(":")[0])
        if doc_path.is_file() and doc_path.suffix.lower() == ".txt":
            try:
                snippet_source = doc_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                snippet_source = meta.title
        snippet = extract_snippet(snippet_source, pos_terms, window=80)
        results.append(
            SearchResult(
                doc_id=doc_id,
                score=score,
                title=meta.title,
                snippet=snippet,
            )
        )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Search a saved inverted index.")
    parser.add_argument("index_path", type=Path, help="Path to saved index file")
    parser.add_argument("query", type=str, help="Search query")
    parser.add_argument("--k", type=int, default=10, help="Number of results to return")
    parser.add_argument("--engine", choices=["merge", "set"], default="merge")
    parser.add_argument("--scorer", choices=["bm25", "tfidf"], default="bm25")
    args = parser.parse_args(argv)

    scorer_obj: Scorer = BM25() if args.scorer == "bm25" else TfIdf()
    with open_index(args.index_path) as ix:
        hits = search(ix, args.query, scorer=scorer_obj, k=args.k, engine=args.engine)
        for rank, res in enumerate(hits, start=1):
            print(f"{rank}. [{res.doc_id}] {res.title} ({res.score:.4f})")
            if res.snippet:
                print(f"   {res.snippet}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
