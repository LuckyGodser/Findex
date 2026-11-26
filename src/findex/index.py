"""Pythonic inverted index implementing the Mapping protocol and context management."""

from __future__ import annotations

import argparse
import functools
import itertools
import time
import tracemalloc
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

from findex.corpus import iter_documents
from findex.decorators import timed
from findex.models import DocMeta, Document, Posting
from findex.tokenize import tokenize, tokenize_with_positions


class Index(Mapping[str, list[Posting]]):
    """In-memory inverted index mapping normalized terms to doc_id-sorted postings."""

    def __init__(
        self,
        postings: dict[str, list[Posting]],
        doc_meta: dict[int, DocMeta],
        *,
        has_positions: bool = True,
    ) -> None:
        self._postings: dict[str, list[Posting]] = postings
        self._doc_meta: dict[int, DocMeta] = doc_meta
        self._has_positions: bool = has_positions
        self._sorted_doc_ids: list[int] = sorted(doc_meta.keys())

    def __len__(self) -> int:
        return len(self._postings)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        return key in self._postings

    def __getitem__(self, term: str) -> list[Posting]:
        return self._postings[term]

    def __iter__(self) -> Iterator[str]:
        return iter(self._postings)

    def __repr__(self) -> str:
        return f"Index(terms={len(self)}, docs={self.num_docs}, positions={self._has_positions})"

    @property
    def num_docs(self) -> int:
        """Total number of indexed documents."""
        return len(self._doc_meta)

    @property
    def has_positions(self) -> bool:
        """Whether positional token offsets are stored in postings."""
        return self._has_positions

    @functools.cached_property
    def avg_doc_length(self) -> float:
        """Mean token length across all indexed documents (cached on first access)."""
        if not self._doc_meta:
            return 0.0
        total = sum(meta.length for meta in self._doc_meta.values())
        return total / len(self._doc_meta)

    def doc_length(self, doc_id: int) -> int:
        """Return token count for `doc_id`."""
        return self._doc_meta[doc_id].length

    def df(self, term: str) -> int:
        """Document frequency of `term` (0 if absent)."""
        plist = self._postings.get(term)
        return len(plist) if plist is not None else 0

    def get_doc_meta(self, doc_id: int) -> DocMeta:
        """Return metadata record for `doc_id`."""
        return self._doc_meta[doc_id]

    def all_doc_ids(self) -> list[int]:
        """Return all indexed `doc_id`s in ascending order."""
        return list(self._sorted_doc_ids)

    def doc_ids_for(self, term: str) -> list[int]:
        """Return sorted `doc_id`s containing `term`."""
        plist = self._postings.get(term)
        if plist is None:
            return []
        return [p.doc_id for p in plist]

    def close(self) -> None:
        """Release cached properties and internal references when exiting context."""
        self.__dict__.pop("avg_doc_length", None)

    @classmethod
    @timed
    def build(cls, docs: Iterable[Document], *, store_positions: bool = True) -> Index:
        """Build an inverted index in a single streaming pass over `docs`."""
        postings_map: defaultdict[str, list[Posting]] = defaultdict(list)
        doc_meta: dict[int, DocMeta] = {}

        # Sort incoming documents only if needed; standard stream yields ascending doc_ids.
        for doc in docs:
            if store_positions:
                term_positions: defaultdict[str, list[int]] = defaultdict(list)
                length = 0
                for tok in tokenize_with_positions(doc.text):
                    term_positions[tok.term].append(tok.position)
                    length += 1
                doc_meta[doc.doc_id] = DocMeta(
                    doc_id=doc.doc_id,
                    path=doc.path,
                    title=doc.title,
                    length=length,
                )
                for term, pos_list in term_positions.items():
                    postings_map[term].append(
                        Posting(
                            doc_id=doc.doc_id,
                            tf=len(pos_list),
                            positions=tuple(pos_list),
                        )
                    )
            else:
                term_counts: defaultdict[str, int] = defaultdict(int)
                length = 0
                for term in tokenize(doc.text):
                    term_counts[term] += 1
                    length += 1
                doc_meta[doc.doc_id] = DocMeta(
                    doc_id=doc.doc_id,
                    path=doc.path,
                    title=doc.title,
                    length=length,
                )
                for term, tf in term_counts.items():
                    postings_map[term].append(Posting(doc_id=doc.doc_id, tf=tf, positions=()))

        # Guarantee postings lists are strictly sorted by doc_id.
        final_postings: dict[str, list[Posting]] = {}
        for term, plist in postings_map.items():
            plist.sort(key=lambda p: p.doc_id)
            final_postings[term] = plist

        return cls(final_postings, doc_meta, has_positions=store_positions)


@contextmanager
def open_index(path: Path) -> Iterator[Index]:
    """Context manager loading an Index from disk and guaranteeing cleanup on exit."""
    from findex.store import load

    index = load(path)
    try:
        yield index
    finally:
        index.close()


def main(argv: list[str] | None = None) -> int:
    from findex.store import save

    parser = argparse.ArgumentParser(description="Build and save an inverted index.")
    parser.add_argument("corpus", type=Path, help="Path to corpus directory or .jsonl file")
    parser.add_argument("--out", type=Path, required=True, help="Destination index path")
    parser.add_argument("--positions", action="store_true", help="Store token positions")
    parser.add_argument("--limit", type=int, default=None, help="Index at most N documents")
    parser.add_argument(
        "--format",
        choices=["binary", "pickle"],
        default="binary",
        help="Serialization format",
    )
    args = parser.parse_args(argv)

    tracemalloc.start()
    t0 = time.perf_counter()

    stream: Iterable[Document] = iter_documents(args.corpus)
    if args.limit is not None:
        stream = itertools.islice(stream, args.limit)

    idx = Index.build(stream, store_positions=args.positions)
    save(idx, args.out, fmt=args.format)

    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"Built {idx!r} -> {args.out} ({args.out.stat().st_size / 1024:.1f} KiB)")
    print(f"Elapsed: {elapsed * 1000:.2f} ms | Peak memory: {peak / 1024:.1f} KiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
