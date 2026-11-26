"""Corpus statistics pipeline and eager-vs-lazy memory benchmark (Lab 01)."""

from __future__ import annotations

import argparse
import itertools
import time
import tracemalloc
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from findex.corpus import iter_documents
from findex.models import Document
from findex.tokenize import tokenize


@dataclass(frozen=True, slots=True)
class CorpusStats:
    """Summary statistics and resource usage for a corpus pass."""

    doc_count: int
    token_count: int
    vocab_size: int
    top_terms: list[tuple[str, int]]
    elapsed_sec: float
    peak_bytes: int


def compute_stats_lazy(docs: Iterable[Document], top_n: int = 50) -> CorpusStats:
    """Compute corpus statistics in a single streaming pass with constant memory overhead."""
    tracemalloc.start()
    t0 = time.perf_counter()

    doc_count = 0
    token_count = 0
    counts: Counter[str] = Counter()

    for doc in docs:
        doc_count += 1
        for tok in tokenize(doc.text):
            counts[tok] += 1
            token_count += 1

    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return CorpusStats(
        doc_count=doc_count,
        token_count=token_count,
        vocab_size=len(counts),
        top_terms=counts.most_common(top_n),
        elapsed_sec=elapsed,
        peak_bytes=peak,
    )


def compute_stats_eager(docs: Iterable[Document], top_n: int = 50) -> CorpusStats:
    """Deliberately materialize all documents and token lists in RAM for comparison."""
    tracemalloc.start()
    t0 = time.perf_counter()

    all_docs = list(docs)
    all_token_lists = [list(tokenize(doc.text)) for doc in all_docs]
    flat_tokens = [tok for toks in all_token_lists for tok in toks]
    counts: Counter[str] = Counter(flat_tokens)

    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return CorpusStats(
        doc_count=len(all_docs),
        token_count=len(flat_tokens),
        vocab_size=len(counts),
        top_terms=counts.most_common(top_n),
        elapsed_sec=elapsed,
        peak_bytes=peak,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute streaming corpus statistics.")
    parser.add_argument("corpus", type=Path, help="Path to corpus directory or .jsonl file")
    parser.add_argument("--limit", type=int, default=None, help="Process only first N documents")
    parser.add_argument(
        "--eager",
        action="store_true",
        help="Run eager (in-memory lists) pipeline instead of lazy generator pipeline",
    )
    args = parser.parse_args(argv)

    stream: Iterable[Document] = iter_documents(args.corpus)
    if args.limit is not None:
        stream = itertools.islice(stream, args.limit)

    stats = compute_stats_eager(stream) if args.eager else compute_stats_lazy(stream)
    mode = "eager" if args.eager else "lazy"
    print(f"Mode:        {mode}")
    print(f"Documents:   {stats.doc_count}")
    print(f"Tokens:      {stats.token_count}")
    print(f"Vocabulary:  {stats.vocab_size}")
    print(f"Elapsed:     {stats.elapsed_sec * 1000:.2f} ms")
    print(f"Peak memory: {stats.peak_bytes / 1024:.1f} KiB")
    print("Top-10 terms:")
    for term, freq in stats.top_terms[:10]:
        print(f"  {term:<20} {freq}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
