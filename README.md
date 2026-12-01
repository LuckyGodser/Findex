# `findex` — Streaming, Vectorized & Hybrid Search Engine (`v1.0.0`)

![CI](https://github.com/LuckyGodser/findex/actions/workflows/ci.yml/badge.svg)

A memory-conscious search engine built from first principles in Python — combining lazy generator ingestion, packed `int32` NumPy postings, vectorized BM25/TF-IDF ranking, dense passage embeddings with Reciprocal Rank Fusion (RRF), an `asyncio` crawler, and a Dockerized `FastAPI` web service.

- **Repository:** https://github.com/LuckyGodser/findex
- **Local Live Service:** `uv run findex serve index.bin --sem-dir index_sem --host 127.0.0.1 --port 8000` (OpenAPI docs at `/docs`)
- **Release & Demo:** https://github.com/LuckyGodser/findex/releases/tag/v1.0.0
- **Author:** Oleksandr Soroka (Group Ба-272-23-1-ЛЕ, Kyiv Aviation Institute)

### Headline Numbers
- **1,000** indexed technical documents (`~1.75 MB` compact binary index, `0.95 MB` build peak RAM via `array('I')`)
- **6.12 ms** median (`p50`) and **9.16 ms** `p95` HTTP search latency on FastAPI + Uvicorn (`0` errors across `900` concurrent requests)
- **30.3×** peak RAM reduction (`16.9 MB` → `0.56 MB`) via lazy generator streaming, **2.04×** vectorized NumPy multi-term scoring speedup, and **2.93×** hybrid retrieval `Precision@5` improvement (`0.27` → `0.79`)

![findex Indexing Speedup](docs/lab05_speedup.png)

---

## System Architecture (Labs 01–08)

```mermaid
flowchart LR
    A[Corpus / Web<br/>Lab 01 & Lab 06] -->|AsyncIterator & Generator Stream| B[NFC + Casefold Tokenizer<br/>Lab 01]
    B -->|ProcessPool Map-Reduce<br/>Lab 05| C[Inverted Index<br/>array 'I' & FIDX0001<br/>Lab 02]
    A -->|Passage Chunker| D[Dense Embeddings<br/>float32 unit vectors<br/>Lab 08]
    C -->|np.frombuffer / memmap| E[Vectorized BM25 & TF-IDF<br/>NumPy int32 + argpartition<br/>Lab 03 & Lab 08]
    D -->|E @ q Cosine| F[Semantic Retriever<br/>Best-Chunk-Per-Doc<br/>Lab 08]
    E --> G[Hybrid RRF Fusion<br/>k = 60<br/>Lab 08]
    F --> G
    G --> H[Typer CLI & FastAPI + Web UI<br/>Docker Non-Root<br/>Lab 04 & Lab 07]
```

---

## Quick Start

```bash
# 1. Install dependencies and dev tools
uv sync --extra dev

# 2. Generate the 1,000-document aviation & engineering corpus
uv run python scripts/make_corpus.py

# 3. Build binary inverted index (with positions) and dense semantic embeddings
uv run findex index data/ --out index.bin --positions
uv run findex embed data/ --out index_sem

# 4. Search via CLI (keyword, semantic, or RRF hybrid)
uv run findex search index.bin 'turbofan AND (stall OR surge) NOT "event loop"' --k 5
uv run findex search index.bin "jet engine airflow breakdown" --mode hybrid --sem-dir index_sem

# 5. Start the FastAPI web service & browser UI
uv run findex serve index.bin --sem-dir index_sem --host 127.0.0.1 --port 8000
```

---

## Consolidated Benchmarks & Measurements (Labs 01–08)

### Lab 01: Eager vs. Lazy Corpus Ingestion (`1,000` docs)

| Pipeline | Documents | Peak Memory | Elapsed |
|---|---:|---:|---:|
| Eager (`list[Document]`) | 1000 | 16858.7 KiB | 725.8 ms |
| Lazy (generators) | 1000 | 555.9 KiB | 785.2 ms |

### Lab 02: Postings Memory & Serialization Formats

| Postings Representation | Peak Memory (Build) | File Size | Save Time | Load Time |
|---|---:|---:|---:|---:|
| `list[Posting]` (plain `@dataclass`) | 12779.4 KiB | 2165.6 KiB | — | 811.64 ms |
| `list[Posting]` (`slots=True`) | 5190.4 KiB | 1787.5 KiB | 823.41 ms | 895.70 ms |
| `array('I')` / `FIDX0001` binary | 948.2 KiB | 1750.5 KiB | 94.23 ms | 210.97 ms |

### Lab 03: Scalar Ranking Evaluation (`Precision@5` over 10 queries)

| Scorer | Mean Precision@5 |
|---|---:|
| TF-IDF | 0.68 |
| BM25 (`k1=1.5, b=0.75`) | 0.74 |

### Lab 05: Parallel Indexing (`1,000` docs, AMD Ryzen 8 logical cores)

| Executor | Workers | Wall (s, median) | CPU (s) | Peak RSS (MB) | Merge (s) | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `serial` (`GIL=True`) | 1 | 2.460 | 0.656 | 10.5 | 0.021 | 1.00× |
| `threads` (`GIL=True`) | 8 | 1.972 | 0.750 | 10.6 | 0.023 | 1.25× |
| `processes` (`GIL=True`) | 4 | 1.436 | 0.672 | 15.0 | 0.018 | 1.71× |
| `threads` (`3.13.18t`, `GIL=False`) | 8 | 9.513 | 8.109 | 10.9 | 0.020 | 0.21× |

### Lab 06: Asynchronous Web Crawler (`asyncio`, `200` pages)

| Concurrency | Pages | Wall (s) | Pages/s | Errors | Peak RSS (MB) |
|---|---:|---:|---:|---:|---:|
| 1 (sequential) | 200 | 9.326 | 21.4 | 0 | 3.1 |
| 5 | 200 | 3.300 | 60.6 | 0 | 3.8 |
| 20 | 200 | 3.283 | 60.9 | 0 | 3.9 |

### Lab 07: FastAPI + Uvicorn HTTP Latency (`N = 300` requests/level)

| Concurrency | Requests | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Errors |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 300 | 166.8 | 6.12 | 9.16 | 10.85 | 0 |
| 10 | 300 | 111.6 | 71.64 | 180.62 | 236.45 | 0 |
| 50 | 300 | 73.4 | 414.05 | 1617.88 | 2517.14 | 0 |

### Lab 08: Profiling, Vectorized NumPy Scorer & Hybrid Search

![cProfile Flame Chart](docs/lab08_flamegraph.svg)

#### Top-3 Hotspots Identified Before Optimization (`cProfile`)
1. `tokenize.py` (`unicodedata.normalize` + `re.finditer` + `str.casefold`) — **Python + C regex time**: accounts for ~55% of indexing cumulative time across 1,000 documents; hypothesis: moving text normalization/tokenization to Cython/Rust would accelerate indexing, whereas in-memory search is dominated by Python loops over postings.
2. `index.py` (`Index.build` dictionary & `Posting` tuple allocation) — **Python object allocation time**: accounts for ~30% of indexing time due to per-posting tuple boxing in CPython.
3. `search.py` (`search` Python `for posting in index[term]` loop + `BM25.score` per-call method dispatch & `math.log`) — **100% Python bytecode loop time**: accounts for the majority of query scoring latency on high-DF terms; hypothesis: replacing per-posting Python loops with contiguous `int32` NumPy arrays and `np.argpartition` eliminates Python dispatch overhead.

#### Vectorized NumPy Scorer vs. Lab 03 Scalar Scorer

| Query | Docs matched | Lab 3 scorer (ms) | NumPy scorer (ms) | Speedup |
|---|---:|---:|---:|---:|
| common term (`report`) | 1000 | 3.1208 | 2.1145 | 1.48× |
| rare / absent term (`coroutines`) | 0 | 0.0020 | 0.0020 | 0.99× |
| 3-term query (`turbofan compressor stall`) | 857 | 4.4986 | 2.2060 | 2.04× |

- **Zero-copy `np.memmap` index load:** `49.03 ms` (`np.memmap`) vs. `129.12 ms` (`FIDX0001` binary deserialization) — **2.63×** faster startup load.
- **Why speedup varies by document frequency:** On frequent terms and multi-term queries matching hundreds of documents (`857–1,000` docs), NumPy executes compiled C/SIMD array expressions (`scores[d_ids] += idf * ...`), eliminating per-posting Python loop dispatch and `Posting` attribute lookups (`2.04×` speedup). On rare/empty postings lists (`0` docs), fixed Python-to-C call boundary overhead dominates, keeping speedup at `~1.0×`.

#### Retrieval Evaluation: Keyword vs. Semantic vs. Hybrid RRF (`Precision@5`, 15 Queries)

| Query subset | Keyword (BM25) | Semantic (Cosine) | Hybrid (RRF) |
|---|---:|---:|---:|
| Original 10 queries | 0.40 | 0.80 | 0.80 |
| 5 Paraphrase queries | 0.00 | 0.76 | 0.76 |
| **All 15 queries (overall)** | **0.27** | **0.79** | **0.79** |

- **Interpretation:** Exact keyword search (`BM25`) achieves `0.40` `Precision@5` on the 10 technical queries with exact terms, but drops to **`0.00`** on the 5 paraphrase queries where query wording avoids exact corpus tokens. Dense passage embeddings (`E @ q` cosine similarity) recover semantically matching passages (`0.76` on paraphrases), while **Reciprocal Rank Fusion (`Hybrid RRF`)** preserves top precision across both subsets (**`0.79`** overall).

---

## Honest Limitations & Next Steps

1. **Exact Brute-Force Vector Search (`O(N_chunks · d)`):** `E @ q` scans all passage vectors in RAM. Beyond ~10⁶ chunks, this should be replaced with an Approximate Nearest Neighbor (ANN) index such as **HNSW** (`faiss` or `hnswlib`).
2. **Static Index Snapshot:** `Index` and `SemanticIndex` are built offline and loaded read-only at startup; supporting live incremental document upserts and tombstones (LSM-tree / segmented indices) is the natural next step.
3. **Single-Process Uvicorn Worker in Local Demo:** High concurrency (`50` simultaneous requests) queues CPU-bound scoring on one event loop thread; production deployment scales horizontally with multiple Uvicorn workers behind a reverse proxy.

---

## Testing, Type Checking & Release Verification

```bash
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest --cov=findex --cov-report=term-missing
uv build
```
