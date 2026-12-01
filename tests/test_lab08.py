"""Tests and benchmarks for Lab 08: NumPy vectorized scorer, memmap, and hybrid RRF."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from findex.api import create_app
from findex.index import Index
from findex.models import Document
from findex.scoring import BM25, TfIdf
from findex.search import search
from findex.semantic import SemanticIndex, reciprocal_rank_fusion
from findex.vector_index import NumpyIndexView


def _sample_docs(tmp_path: Path) -> list[Document]:
    raw = [
        (
            "doc0.txt",
            "Turbofan Compressor Stall Analysis",
            "High-bypass turbofan compressor stall and surge telemetry report report report.",
        ),
        (
            "doc1.txt",
            "Fly-By-Wire Airspeed Protection",
            "Digital flight control laws protect airspeed envelope during turbulence.",
        ),
        (
            "doc2.txt",
            "Asyncio Event Loop Optimization",
            "Non-blocking coroutines and event loop performance optimization in Python.",
        ),
        (
            "doc3.txt",
            "ADS-B Avionics Transponder",
            "Aircraft position telemetry broadcast via ADS-B transponder packets.",
        ),
    ]
    docs: list[Document] = []
    for doc_id, (fname, title, text) in enumerate(raw):
        fpath = tmp_path / fname
        fpath.write_text(text, encoding="utf-8")
        docs.append(Document(doc_id=doc_id, path=str(fpath), title=title, text=text))
    return docs


@pytest.mark.parametrize("scorer", [BM25(), TfIdf()])
@pytest.mark.parametrize(
    "query",
    [
        "report",
        "turbofan OR asyncio",
        '"fly-by-wire" airspeed',
        "turbofan AND (stall OR surge) NOT hydraulic",
    ],
)
def test_numpy_scorer_matches_lab3_python_scorer_identically(
    tmp_path: Path,
    scorer: BM25 | TfIdf,
    query: str,
) -> None:
    docs = _sample_docs(tmp_path)
    ix = Index.build(docs, store_positions=True)

    py_hits = search(ix, query, scorer=scorer, k=10, backend="python")
    np_hits = search(ix, query, scorer=scorer, k=10, backend="numpy")

    assert [h.doc_id for h in np_hits] == [h.doc_id for h in py_hits]
    for np_h, py_h in zip(np_hits, py_hits, strict=True):
        assert math.isclose(np_h.score, py_h.score, rel_tol=1e-12, abs_tol=1e-12)


def test_memmap_roundtrip_preserves_postings_and_scores(tmp_path: Path) -> None:
    docs = _sample_docs(tmp_path)
    ix = Index.build(docs, store_positions=True)
    view = NumpyIndexView.from_index(ix)

    mm_dir = tmp_path / "memmap_store"
    view.save_memmap(mm_dir)
    loaded_view = NumpyIndexView.load_memmap(mm_dir)

    hits_mem = search(ix, "turbofan OR report", backend="numpy", numpy_view=view, k=5)
    hits_mmap = search(ix, "turbofan OR report", backend="numpy", numpy_view=loaded_view, k=5)
    assert hits_mmap == hits_mem


def test_semantic_embeddings_and_hybrid_rrf_search(tmp_path: Path) -> None:
    docs = _sample_docs(tmp_path)
    ix = Index.build(docs, store_positions=True)
    sem = SemanticIndex.build(docs, use_sbert=False)

    norms = np.linalg.norm(sem.embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    sem_dir = tmp_path / "index_sem"
    sem.save(sem_dir)
    reloaded_sem = SemanticIndex.load(sem_dir)

    sem_hits = search(ix, "non-blocking coroutines", mode="semantic", semantic_index=reloaded_sem)
    assert sem_hits
    assert sem_hits[0].doc_id == 2

    hyb_hits = search(ix, "turbofan stall", mode="hybrid", semantic_index=reloaded_sem, k=3)
    assert hyb_hits
    assert hyb_hits[0].doc_id == 0

    fused = reciprocal_rank_fusion([[0, 1], [1, 2]], rrf_k=60)
    assert fused[0][0] == 1


def test_api_supports_keyword_semantic_and_hybrid_modes(tmp_path: Path) -> None:
    docs = _sample_docs(tmp_path)
    ix = Index.build(docs, store_positions=True)
    sem = SemanticIndex.build(docs, use_sbert=False)

    app = create_app(index=ix, semantic_index=sem)
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["semantic_loaded"] is True

        res = client.get("/search", params={"q": "turbofan stall", "mode": "hybrid", "k": 3})
        assert res.status_code == 200
        body = res.json()
        assert body["mode"] == "hybrid"
        assert body["hits"][0]["doc_id"] == 0


def test_benchmark_search_numpy(tmp_path: Path, benchmark: Any) -> None:
    docs = _sample_docs(tmp_path)
    ix = Index.build(docs, store_positions=True)
    result = benchmark(search, ix, "turbofan OR report", backend="numpy", k=5)
    assert len(result) >= 1


def test_benchmark_build_index(tmp_path: Path, benchmark: Any) -> None:
    docs = _sample_docs(tmp_path)
    built = benchmark(Index.build, docs, store_positions=True)
    assert built.num_docs == 4
