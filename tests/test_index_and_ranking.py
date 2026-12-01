"""Tests for Index dunder protocols, persistence round-trips, query AST, and ranking."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from findex.index import Index, open_index
from findex.models import Document, Posting
from findex.query import And, Not, Or, Phrase, QuerySyntaxError, Term, parse_query
from findex.scoring import BM25, Scorer, TfIdf
from findex.search import _cached_candidate_eval, extract_snippet, search
from findex.store import load, save


def test_index_dunder_protocols(built_index: Index) -> None:
    assert len(built_index) > 10
    assert "turbofan" in built_index
    assert "nonexistent_xyz" not in built_index
    assert isinstance(built_index["turbofan"], list)
    assert "Index(terms=" in repr(built_index)
    assert built_index.num_docs == 6
    assert built_index.avg_doc_length > 0
    assert set(built_index) == set(built_index.keys())
    with pytest.raises(KeyError):
        _ = built_index["nonexistent_xyz"]


def test_posting_is_hashable() -> None:
    p1 = Posting(doc_id=1, tf=2, positions=(0, 5))
    p2 = Posting(doc_id=1, tf=2, positions=(0, 5))
    assert hash(p1) == hash(p2)
    assert len({p1, p2}) == 1


@pytest.mark.parametrize("fmt", ["binary", "pickle"])
def test_save_load_roundtrip(built_index: Index, tmp_path: Path, fmt: str) -> None:
    out = tmp_path / f"index.{fmt}"
    save(built_index, out, fmt=fmt)  # type: ignore[arg-type]
    with open_index(out) as loaded:
        assert len(loaded) == len(built_index)
        assert loaded.num_docs == built_index.num_docs
        assert dict(loaded.items()) == dict(built_index.items())


def test_query_parser_ast_and_operators() -> None:
    assert parse_query("a OR b c") == Or(Term("a"), And(Term("b"), Term("c")))
    composed = Term("a") | (Term("b") & ~Term("c"))
    assert parse_query("a OR (b AND NOT c)") == composed
    assert parse_query('"event loop"') == Phrase(("event", "loop"))

    with pytest.raises(QuerySyntaxError):
        parse_query("")
    with pytest.raises(QuerySyntaxError):
        parse_query('"unclosed phrase')
    with pytest.raises(QuerySyntaxError):
        parse_query("(a OR b")


def test_boolean_and_phrase_evaluation(built_index: Index) -> None:
    assert parse_query('"event loop"').evaluate(built_index) == [2]
    assert parse_query("turbofan NOT maintenance").evaluate(built_index) == [0, 5]
    assert parse_query("(async OR авіаційна)").evaluate(built_index) == [2, 4]


def test_ranking_sanity_checks(built_index: Index) -> None:
    assert isinstance(BM25(), Scorer)
    assert isinstance(TfIdf(), Scorer)

    # 1. Rare term outranks common term
    rare_hits = search(built_index, "coroutines OR turbofan", scorer=BM25())
    assert rare_hits[0].doc_id == 2

    # 2. BM25 saturation: 25 repetitions in doc 5 saturate near k1+1 rather than scaling 25x
    bm25_hits = search(built_index, "turbofan diagnostics", scorer=BM25())
    scores_by_id = {h.doc_id: h.score for h in bm25_hits}
    assert {0, 5}.issubset(scores_by_id.keys())
    assert scores_by_id[5] < scores_by_id[0] * 1.5

    # 3. Short matching doc outranks very long doc with single match
    short_vs_long = search(built_index, "diagnostics", scorer=BM25())
    assert short_vs_long[0].doc_id == 0
    assert short_vs_long[-1].doc_id == 5


def test_snippet_highlighting_and_cache_hit(
    built_index: Index,
    caplog: pytest.LogCaptureFixture,
) -> None:
    snip = extract_snippet("Compressor blade inspection prevents stall.", ["stall"])
    assert "[stall]" in snip

    _cached_candidate_eval.cache_clear()
    with caplog.at_level(logging.DEBUG):
        _ = search(built_index, "fly-by-wire")
        _ = search(built_index, "fly-by-wire")
    assert any("Cache hit" in rec.message for rec in caplog.records)


@given(
    st.lists(
        st.text(alphabet="abcde ", min_size=1, max_size=30),
        min_size=1,
        max_size=6,
    )
)
def test_hypothesis_index_postings_sorted_and_roundtrip(
    tmp_path_factory: pytest.TempPathFactory,
    texts: list[str],
) -> None:
    docs = [
        Document(doc_id=i, path=f"d{i}.txt", title=f"Doc {i}", text=t) for i, t in enumerate(texts)
    ]
    ix = Index.build(docs, store_positions=True)
    for plist in ix.values():
        doc_ids = [p.doc_id for p in plist]
        assert doc_ids == sorted(set(doc_ids))

    tmp_file = tmp_path_factory.mktemp("hyp") / "ix.bin"
    save(ix, tmp_file, fmt="binary")
    restored = load(tmp_file)
    assert dict(restored.items()) == dict(ix.items())
