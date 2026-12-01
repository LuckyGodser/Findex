"""FastAPI HTTP search service and interactive Web UI for `findex` (keyword + hybrid)."""

from __future__ import annotations

import json
import logging
import os
import time
from collections import Counter
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, cast

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel
from starlette.middleware.base import RequestResponseEndpoint

from findex.index import Index
from findex.query import EngineMode, QuerySyntaxError
from findex.scoring import BM25, Scorer, TfIdf
from findex.search import ScorerName, SearchMode, get_numpy_view, search
from findex.semantic import SemanticIndex
from findex.store import load
from findex.vector_index import NumpyIndexView

log = logging.getLogger(__name__)

DEFAULT_INDEX_PATH = Path("index.bin")
DEFAULT_SEMANTIC_DIR = Path("index_sem")


@dataclass(slots=True)
class _ServiceState:
    """Typed runtime state managed by the FastAPI lifespan context."""

    index: Index | None = None
    numpy_view: NumpyIndexView | None = None
    semantic_index: SemanticIndex | None = None
    index_path: Path | None = None
    started_at: float = 0.0


class HealthResponse(BaseModel):
    """Service liveness and loaded index status."""

    status: Literal["ok", "degraded"]
    index_loaded: bool
    semantic_loaded: bool
    num_docs: int
    num_terms: int
    uptime_s: float


class TermFreqItem(BaseModel):
    """Collection-wide term frequency summary."""

    term: str
    collection_tf: int
    doc_freq: int


class StatsResponse(BaseModel):
    """Inverted index summary statistics."""

    num_docs: int
    total_tokens: int
    vocab_size: int
    avg_doc_length: float
    has_positions: bool
    semantic_chunks: int
    top_terms: list[TermFreqItem]


class SearchHitResponse(BaseModel):
    """Single ranked search result item."""

    rank: int
    doc_id: int
    score: float
    title: str
    snippet: str


class SearchResponse(BaseModel):
    """Ranked search response envelope."""

    query: str
    mode: SearchMode
    scorer: ScorerName
    engine: EngineMode
    elapsed_ms: float
    total_hits: int
    hits: list[SearchHitResponse]


class DocDetailResponse(BaseModel):
    """Metadata and full text for a single indexed document."""

    doc_id: int
    title: str
    path: str
    length: int
    text: str | None


class ErrorResponse(BaseModel):
    """Standard JSON error payload."""

    detail: str


_SEARCH_UI_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>findex v1.0.0 — Hybrid Search Engine</title>
  <style>
    :root {
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent-hover: #0284c7;
      --highlight: #fde047;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    .container { max-width: 900px; margin: 0 auto; padding: 2rem 1.25rem; }
    header { display: flex; justify-content: space-between; align-items: center; gap: 1rem; }
    h1 { margin: 0; font-size: 1.65rem; letter-spacing: -0.02em; }
    h1 span { color: var(--accent); }
    .badge {
      background: var(--card);
      border: 1px solid var(--border);
      padding: 0.35rem 0.75rem;
      border-radius: 999px;
      font-size: 0.85rem;
      color: var(--muted);
    }
    .search-bar {
      display: flex;
      flex-wrap: wrap;
      gap: 0.6rem;
      margin: 1.5rem 0 1rem;
    }
    input[type="text"] {
      flex: 1 1 300px;
      padding: 0.75rem 1rem;
      border-radius: 0.5rem;
      border: 1px solid var(--border);
      background: var(--card);
      color: var(--text);
      font-size: 1rem;
    }
    select, button {
      padding: 0.75rem 0.9rem;
      border-radius: 0.5rem;
      border: 1px solid var(--border);
      background: var(--card);
      color: var(--text);
      font-size: 0.92rem;
      cursor: pointer;
    }
    button {
      background: var(--accent);
      color: #0f172a;
      font-weight: 600;
      border: none;
    }
    button:hover { background: var(--accent-hover); color: #fff; }
    .meta { color: var(--muted); font-size: 0.9rem; margin-bottom: 1rem; }
    .error {
      background: #450a0a;
      border: 1px solid #dc2626;
      color: #fecaca;
      padding: 0.75rem 1rem;
      border-radius: 0.5rem;
      margin-bottom: 1rem;
      display: none;
    }
    .hit {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 0.6rem;
      padding: 1rem 1.2rem;
      margin-bottom: 0.85rem;
    }
    .hit-header {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 0.75rem;
    }
    .hit-title {
      color: var(--accent);
      font-weight: 600;
      font-size: 1.05rem;
      text-decoration: none;
      cursor: pointer;
    }
    .hit-title:hover { text-decoration: underline; }
    .hit-score { color: var(--muted); font-size: 0.82rem; font-family: monospace; }
    .hit-snippet { margin: 0.45rem 0 0; color: #cbd5e1; font-size: 0.95rem; }
    mark { background: rgba(253, 224, 71, 0.22); color: var(--highlight); padding: 0 2px; }
    dialog {
      max-width: 740px;
      width: 92%;
      background: var(--card);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 0.75rem;
      padding: 1.5rem;
    }
    dialog::backdrop { background: rgba(2, 6, 23, 0.75); }
    pre {
      white-space: pre-wrap;
      word-break: break-word;
      background: var(--bg);
      padding: 1rem;
      border-radius: 0.5rem;
      max-height: 60vh;
      overflow-y: auto;
      font-size: 0.9rem;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1><span>findex</span> v1.0.0</h1>
      <div class="badge" id="statsBadge">Loading index stats...</div>
    </header>
    <form class="search-bar" id="searchForm">
      <input
        type="text"
        id="queryInput"
        placeholder="Try: turbofan AND stall, or jet engine airflow"
        required
      />
      <select id="modeSelect" aria-label="Search Mode">
        <option value="keyword" selected>Keyword</option>
        <option value="semantic">Semantic</option>
        <option value="hybrid">Hybrid (RRF)</option>
      </select>
      <select id="scorerSelect" aria-label="Scorer">
        <option value="bm25" selected>BM25</option>
        <option value="tfidf">TF-IDF</option>
      </select>
      <select id="kSelect" aria-label="Top K">
        <option value="5">Top 5</option>
        <option value="10" selected>Top 10</option>
        <option value="25">Top 25</option>
      </select>
      <button type="submit">Search</button>
    </form>
    <div class="error" id="errorBox"></div>
    <div class="meta" id="metaBox"></div>
    <div id="resultsBox"></div>
  </div>

  <dialog id="docDialog">
    <div style="display:flex;justify-content:space-between;
                align-items:center;margin-bottom:0.75rem;">
      <strong id="docTitle">Document</strong>
      <button type="button" onclick="document.getElementById('docDialog').close()">Close</button>
    </div>
    <div class="meta" id="docMeta"></div>
    <pre id="docText"></pre>
  </dialog>

  <script>
    async function loadStats() {
      try {
        const res = await fetch('/stats');
        if (!res.ok) return;
        const data = await res.json();
        const semTag = data.semantic_chunks > 0 ? ` · ${data.semantic_chunks} passages` : '';
        const d = data.num_docs.toLocaleString();
        const v = data.vocab_size.toLocaleString();
        document.getElementById('statsBadge').textContent = `${d} docs · ${v} terms${semTag}`;
      } catch (_) {}
    }

    function formatSnippet(raw) {
      const escaped = raw
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;');
      return escaped.replace(/\[([^\]]+)\]/g, '<mark>$1</mark>');
    }

    async function openDoc(docId) {
      const res = await fetch(`/docs/${docId}`);
      if (!res.ok) return;
      const doc = await res.json();
      document.getElementById('docTitle').textContent = `[#${doc.doc_id}] ${doc.title}`;
      document.getElementById('docMeta').textContent =
        `Path: ${doc.path} · Tokens: ${doc.length}`;
      document.getElementById('docText').textContent =
        doc.text || '(Source text file not mounted in container)';
      document.getElementById('docDialog').showModal();
    }

    document.getElementById('searchForm').addEventListener('submit', async (e) => {
      e.preventDefault();
      const q = document.getElementById('queryInput').value.trim();
      const mode = document.getElementById('modeSelect').value;
      const scorer = document.getElementById('scorerSelect').value;
      const k = document.getElementById('kSelect').value;
      const errBox = document.getElementById('errorBox');
      const metaBox = document.getElementById('metaBox');
      const resultsBox = document.getElementById('resultsBox');
      errBox.style.display = 'none';
      resultsBox.innerHTML = '';

      const params = new URLSearchParams({ q, mode, scorer, k });
      const res = await fetch(`/search?${params.toString()}`);
      const data = await res.json();
      if (!res.ok) {
        errBox.textContent = data.detail || 'Query error';
        errBox.style.display = 'block';
        metaBox.textContent = '';
        return;
      }

      const ms = data.elapsed_ms.toFixed(2);
      const tag = `${data.mode.toUpperCase()} / ${data.scorer.toUpperCase()}`;
      metaBox.textContent = `Found ${data.total_hits} results in ${ms} ms [${tag}]`;
      for (const hit of data.hits) {
        const card = document.createElement('div');
        card.className = 'hit';
        card.innerHTML = `
          <div class="hit-header">
            <a class="hit-title" onclick="openDoc(${hit.doc_id})">${hit.rank}. ${hit.title}</a>
            <span class="hit-score">doc_id=${hit.doc_id} · score=${hit.score.toFixed(4)}</span>
          </div>
          <p class="hit-snippet">${formatSnippet(hit.snippet)}</p>
        `;
        resultsBox.appendChild(card);
      }
    });

    loadStats();
  </script>
</body>
</html>
"""


def _read_document_text(raw_path: str) -> str | None:
    """Resolve plain-text or JSONL-line document source if present on disk."""
    direct = Path(raw_path)
    if direct.is_file():
        return direct.read_text(encoding="utf-8", errors="replace")

    if ":" in raw_path:
        file_part, _, line_part = raw_path.rpartition(":")
        candidate = Path(file_part)
        if candidate.is_file() and line_part.isdigit():
            target_line = int(line_part)
            with candidate.open("r", encoding="utf-8", errors="replace") as handle:
                for idx, line in enumerate(handle, start=1):
                    if idx == target_line:
                        try:
                            parsed: object = json.loads(line)
                            if isinstance(parsed, dict):
                                record = cast(dict[str, Any], parsed)
                                text_val = record.get("text")
                                if isinstance(text_val, str):
                                    return text_val
                        except json.JSONDecodeError:
                            return None
                        break
    return None


def create_app(
    *,
    index: Index | None = None,
    index_path: Path | None = None,
    semantic_index: SemanticIndex | None = None,
    semantic_dir: Path | None = None,
) -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    state = _ServiceState(
        index=index,
        numpy_view=get_numpy_view(index) if index is not None else None,
        semantic_index=semantic_index,
        index_path=index_path,
        started_at=time.monotonic(),
    )

    @asynccontextmanager
    async def lifespan(_application: FastAPI) -> AsyncGenerator[None, None]:
        state.started_at = time.monotonic()
        owns_index = False
        if state.index is None:
            env_path = os.environ.get("FINDEX_INDEX_PATH")
            resolved = (
                state.index_path
                if state.index_path is not None
                else (Path(env_path) if env_path else DEFAULT_INDEX_PATH)
            )
            if resolved.exists():
                log.info("Loading inverted index from %s", resolved)
                state.index = load(resolved)
                state.numpy_view = get_numpy_view(state.index)
                state.index_path = resolved
                owns_index = True
            else:
                log.warning("Index path %s not found at startup; /search will return 503", resolved)

        if state.semantic_index is None:
            env_sem = os.environ.get("FINDEX_SEMANTIC_DIR")
            resolved_sem = (
                semantic_dir
                if semantic_dir is not None
                else (Path(env_sem) if env_sem else DEFAULT_SEMANTIC_DIR)
            )
            if resolved_sem.exists() and (resolved_sem / "semantic_meta.json").exists():
                log.info("Loading semantic embeddings from %s", resolved_sem)
                state.semantic_index = SemanticIndex.load(resolved_sem)

        try:
            yield
        finally:
            if owns_index and state.index is not None:
                state.index.close()
                state.index = None
                state.numpy_view = None

    application = FastAPI(
        title="findex Search API",
        description="Keyword, Semantic, and RRF-Hybrid search over a vectorized inverted index.",
        version="1.0.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def timing_middleware(request: Request, call_next: RequestResponseEndpoint) -> Response:
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.3f}"
        log.info(
            "%s %s -> %d (%.2f ms)",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response

    def _require_index() -> Index:
        if state.index is None:
            raise HTTPException(
                status_code=503,
                detail="Search index is not loaded on the server.",
            )
        return state.index

    @application.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def search_ui() -> HTMLResponse:
        return HTMLResponse(content=_SEARCH_UI_HTML)

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    async def health() -> HealthResponse:
        ix = state.index
        return HealthResponse(
            status="ok" if ix is not None else "degraded",
            index_loaded=ix is not None,
            semantic_loaded=state.semantic_index is not None,
            num_docs=ix.num_docs if ix is not None else 0,
            num_terms=len(ix) if ix is not None else 0,
            uptime_s=round(max(0.0, time.monotonic() - state.started_at), 3),
        )

    @application.get(
        "/stats",
        response_model=StatsResponse,
        responses={503: {"model": ErrorResponse}},
        tags=["system"],
    )
    async def stats(
        top: Annotated[int, Query(ge=1, le=100, description="Number of top terms.")] = 15,
    ) -> StatsResponse:
        ix = _require_index()
        total_tokens = sum(ix.doc_length(did) for did in ix.all_doc_ids())
        term_totals: Counter[str] = Counter()
        for term, plist in ix.items():
            term_totals[term] = sum(p.tf for p in plist)

        top_items = [
            TermFreqItem(term=term, collection_tf=tf_sum, doc_freq=ix.df(term))
            for term, tf_sum in term_totals.most_common(top)
        ]
        sem_chunks = (
            int(state.semantic_index.embeddings.shape[0]) if state.semantic_index is not None else 0
        )
        return StatsResponse(
            num_docs=ix.num_docs,
            total_tokens=total_tokens,
            vocab_size=len(ix),
            avg_doc_length=round(ix.avg_doc_length, 4),
            has_positions=ix.has_positions,
            semantic_chunks=sem_chunks,
            top_terms=top_items,
        )

    @application.get(
        "/search",
        response_model=SearchResponse,
        responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
        tags=["search"],
    )
    async def search_endpoint(
        q: Annotated[str, Query(min_length=1, max_length=500, description="Search query.")],
        k: Annotated[int, Query(ge=1, le=100, description="Maximum number of results.")] = 10,
        scorer: Annotated[ScorerName, Query(description="Ranking algorithm.")] = "bm25",
        engine: Annotated[EngineMode, Query(description="Boolean intersection engine.")] = "merge",
        mode: Annotated[SearchMode, Query(description="Retrieval mode.")] = "keyword",
    ) -> SearchResponse:
        ix = _require_index()
        if not q.strip():
            raise HTTPException(status_code=400, detail="Query string must not be blank.")

        scorer_impl: Scorer = BM25() if scorer == "bm25" else TfIdf()
        t0 = time.perf_counter()
        try:
            raw_hits = search(
                ix,
                q,
                scorer=scorer_impl,
                k=k,
                engine=engine,
                backend="numpy",
                numpy_view=state.numpy_view,
                mode=mode,
                semantic_index=state.semantic_index,
            )
        except (QuerySyntaxError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        hits = [
            SearchHitResponse(
                rank=rank,
                doc_id=hit.doc_id,
                score=round(hit.score, 6),
                title=hit.title,
                snippet=hit.snippet,
            )
            for rank, hit in enumerate(raw_hits, start=1)
        ]
        return SearchResponse(
            query=q,
            mode=mode,
            scorer=scorer,
            engine=engine,
            elapsed_ms=round(elapsed_ms, 3),
            total_hits=len(hits),
            hits=hits,
        )

    @application.get(
        "/docs/{doc_id}",
        response_model=DocDetailResponse,
        responses={404: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
        tags=["documents"],
    )
    async def get_document(doc_id: int) -> DocDetailResponse:
        ix = _require_index()
        try:
            meta = ix.get_doc_meta(doc_id)
        except KeyError as exc:
            raise HTTPException(
                status_code=404,
                detail=f"Document {doc_id} not found in index.",
            ) from exc

        return DocDetailResponse(
            doc_id=meta.doc_id,
            title=meta.title,
            path=meta.path,
            length=meta.length,
            text=_read_document_text(meta.path),
        )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        log.exception("Unhandled server error: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error."},
        )

    return application


app = create_app()
