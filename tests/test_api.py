"""Integration tests for the FastAPI search service using TestClient."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from findex.api import create_app
from findex.index import Index
from findex.models import Document
from findex.store import save


def _build_sample_corpus(tmp_path: Path) -> tuple[Index, Path]:
    docs_data = [
        (
            "doc0.txt",
            "Turbofan Engine Diagnostics",
            "High-bypass turbofan compressor stall and surge telemetry analysis.",
        ),
        (
            "doc1.txt",
            "Fly-By-Wire Control Laws",
            "Primary fly-by-wire flight control computer airspeed envelope protection.",
        ),
        (
            "doc2.txt",
            "Async Python Event Loop",
            "Structured concurrency with asyncio TaskGroup and coroutines.",
        ),
    ]
    documents: list[Document] = []
    for doc_id, (filename, title, text) in enumerate(docs_data):
        file_path = tmp_path / filename
        file_path.write_text(text, encoding="utf-8")
        documents.append(
            Document(
                doc_id=doc_id,
                path=str(file_path),
                title=title,
                text=text,
            )
        )

    ix = Index.build(documents, store_positions=True)
    index_path = tmp_path / "index.bin"
    save(ix, index_path, fmt="binary")
    return ix, index_path


def test_api_health_stats_search_and_docs(tmp_path: Path) -> None:
    _, index_path = _build_sample_corpus(tmp_path)
    app = create_app(index_path=index_path)

    with TestClient(app) as client:
        # 1. HTML UI at root
        ui_res = client.get("/")
        assert ui_res.status_code == 200
        assert "text/html" in ui_res.headers["content-type"]
        assert "findex" in ui_res.text

        # 2. Health check
        health_res = client.get("/health")
        assert health_res.status_code == 200
        health_json = health_res.json()
        assert health_json["status"] == "ok"
        assert health_json["index_loaded"] is True
        assert health_json["num_docs"] == 3
        assert "X-Process-Time-Ms" in health_res.headers

        # 3. Index statistics
        stats_res = client.get("/stats", params={"top": 5})
        assert stats_res.status_code == 200
        stats_json = stats_res.json()
        assert stats_json["num_docs"] == 3
        assert stats_json["has_positions"] is True
        assert len(stats_json["top_terms"]) == 5

        # 4. Boolean + phrase search (BM25)
        search_res = client.get(
            "/search",
            params={"q": "turbofan AND (stall OR surge)", "k": 5, "scorer": "bm25"},
        )
        assert search_res.status_code == 200
        search_json = search_res.json()
        assert search_json["total_hits"] == 1
        assert search_json["hits"][0]["doc_id"] == 0
        assert search_json["hits"][0]["title"] == "Turbofan Engine Diagnostics"
        assert "[turbofan]" in search_json["hits"][0]["snippet"].lower()

        # 5. Phrase search with TF-IDF
        phrase_res = client.get(
            "/search",
            params={"q": '"fly-by-wire" airspeed', "scorer": "tfidf"},
        )
        assert phrase_res.status_code == 200
        assert phrase_res.json()["hits"][0]["doc_id"] == 1

        # 6. Document detail endpoint
        doc_res = client.get("/docs/0")
        assert doc_res.status_code == 200
        doc_json = doc_res.json()
        assert doc_json["doc_id"] == 0
        assert "compressor stall" in doc_json["text"]

        # 7. Missing document -> 404
        missing_res = client.get("/docs/999")
        assert missing_res.status_code == 404


def test_api_bad_queries_return_400_and_422(tmp_path: Path) -> None:
    ix, _ = _build_sample_corpus(tmp_path)
    app = create_app(index=ix)

    with TestClient(app) as client:
        syntax_err = client.get("/search", params={"q": "turbofan AND OR surge"})
        assert syntax_err.status_code == 400
        assert "detail" in syntax_err.json()

        blank_err = client.get("/search", params={"q": "   "})
        assert blank_err.status_code == 400

        empty_err = client.get("/search", params={"q": ""})
        assert empty_err.status_code == 422
