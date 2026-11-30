# `findex` — Streaming Inverted-Index Search Engine (Labs 01–07)

![CI](https://github.com/LuckyGodser/findex/actions/workflows/ci.yml/badge.svg)

A memory-conscious search engine built from first principles in Python (`src/` layout, `uv`-managed, strictly typed for `pyright`, tested with `pytest` and `Hypothesis`, and packaged as a `typer` + `rich` CLI and `FastAPI` web service).

**Author:** Oleksandr Soroka (Group Ба-272-23-1-ЛЕ, Kyiv Aviation Institute)

---

## Quick Start

```bash
# 1. Install dependencies and dev tools
uv sync --all-extras --dev

# 2. Generate the 1,000-document aviation & engineering corpus under data/ (ignored by git)
uv run python scripts/make_corpus.py

# 3. Build and save the binary inverted index with token positions
uv run findex index data/ --out index.bin --positions

# 4. Run ranked BM25 / TF-IDF searches with boolean & phrase syntax
uv run findex search index.bin 'turbofan AND (stall OR surge) NOT "event loop"' --k 5
uv run findex search index.bin '"fly-by-wire" airspeed' --scorer tfidf --json

# 5. Inspect index statistics or start the HTTP search service
uv run findex stats index.bin
uv run findex serve index.bin --host 127.0.0.1 --port 8000
```

---

## Corpus & Tokenization Policy (Lab 01)

- **Corpus source:** Synthetic multi-topic technical corpus (`scripts/make_corpus.py`, 1,000 plain-text reports covering turbofan diagnostics, fly-by-wire flight control, Python generators, ADS-B avionics, and Ukrainian aviation safety notes). `data/` is excluded via `.gitignore`.
- **Unicode & normalization:** Every document is normalized with `unicodedata.normalize("NFC", text)` followed by locale-independent `str.casefold()` (so `"Straße"` and `"STRASSE"` both become `"strasse"`, and `"café"` matches `"cafe\u0301"`).
- **Token boundaries (`re.finditer`):** Uses `r"\w+(?:['\u2019-]\w+)*"`:
  - Preserves internal apostrophes (`don't`, `п'ять`) and hyphenated technical terms (`fly-by-wire`, `turbofan-engine`) as single tokens.
  - Preserves digits and alphanumeric identifiers (`737`, `272`).
  - Strips surrounding punctuation and whitespace lazily without materializing token lists.

---

## Benchmarks & Measurements (Labs 01–03)

Reproduce all tables below on any machine via:

```bash
uv run python scripts/run_benchmarks.py
```

### Lab 01: Eager vs. Lazy Stats

| Version | Documents | Peak memory | Elapsed |
|---|---:|---:|---:|
| eager (lists) | 1000 | 16858.7 KiB | 725.8 ms |
| lazy (generators) | 1000 | 555.9 KiB | 785.2 ms |

### Lab 02: Postings Memory Study

| Postings representation | Peak memory (build) | Index file size | Load time |
|---|---:|---:|---:|
| list[Posting] (plain @dataclass) | 12779.4 KiB | 2165.6 KiB | 811.64 ms |
| list[Posting] (slots=True) | 5190.4 KiB | 1787.5 KiB | 895.70 ms |
| array('I') pairs (doc_ids, tfs) | 948.2 KiB | 1750.5 KiB | 637.02 ms |

### Lab 02: Serialization Formats

| Format | File size | Save time | Load time |
|---|---:|---:|---:|
| Custom binary (`array('I')`) | 1750.5 KiB | 94.23 ms | 210.97 ms |
| Python `pickle` | 1787.5 KiB | 823.41 ms | 291.95 ms |

### Lab 02: Two-Pointer Merge vs. Set Intersection (1,000 iterations)

| Term pair | Merge time | Set time |
|---|---:|---:|
| Common terms (`and` & `report`) | 301.40 ms | 94.79 ms |
| Rare terms (`0000` & `0001`) | 0.58 ms | 0.71 ms |

### Lab 03: Ranking Evaluation (Precision@5 over 10 queries)

| Scorer | Mean Precision@5 |
|---|---:|
| TF-IDF | 0.68 |
| BM25 (`k1=1.5, b=0.75`) | 0.74 |

### Why Eager vs. Lazy Memory Differs (Lab 01)

In the **eager** pipeline, `list(docs)` retains all 1,000 `Document` objects and their full text strings simultaneously in RAM, and `[list(tokenize(doc.text)) for doc in all_docs]` allocates a second copy of every token string inside nested Python lists before `Counter` even starts. In the **lazy** generator pipeline (`iter_documents` chained into `tokenize`), only a single `Document` and its current `re.Match` exist in memory at any instant; once a document's tokens are counted, its strings become eligible for garbage collection immediately, leaving only the compact vocabulary `Counter` in RAM.

### Where the Bytes Go in Postings Representations (Lab 02)

1. **Plain `@dataclass` (`list[PostingPlain]`):** Every posting instance carries a per-object `__dict__` (~104 bytes) plus standard object header overhead, inflating RAM usage by several multiples.
2. **`@dataclass(frozen=True, slots=True)` (`list[Posting]`):** Eliminates per-instance `__dict__` and weakref pointers by storing fields in fixed C-level descriptor slots, cutting memory per posting by roughly 2–3× while keeping postings immutable and hashable.
3. **`array('I')` pairs (`doc_ids`, `tfs`):** Eliminates per-posting Python object headers entirely, packing unsigned 32-bit integers into contiguous 4-byte C buffers (9× smaller than 28-byte Python `int` objects).

**Security note on `pickle`:** `store.load_pickle()` is restricted strictly to locally generated index files. Because `pickle.load()` executes arbitrary Python bytecode during deserialization, untrusted or network-downloaded index files must only be loaded via the safe `FIDX0001` binary format (`store.load_binary()`).

---

## Ranking Sanity Checks & Caching (Lab 03)

1. **Rare vs. common term weighting:** Querying `coroutines OR turbofan` ranks the document containing the rare term `coroutines` above documents matching only the frequent term `turbofan` due to higher IDF weight (`log(1 + (N - df + 0.5) / (df + 0.5))`).
2. **BM25 term-frequency saturation (`k1 = 1.5`):** Repeating `turbofan` 25 times in a document yields diminishing marginal score increases compared to linear TF, preventing keyword stuffing from dominating concise relevant reports.
3. **Document-length normalization (`b = 0.75`):** A concise report matching `diagnostics` outranks a verbose multi-page manual containing a single occurrence of `diagnostics`.
4. **Decorators & caching:** `@timed` logs millisecond durations for `Index.build`, `search`, `save_*`, and `load_*` when invoked with `-vv`; `@functools.lru_cache(maxsize=256)` memoizes parsed AST evaluation for repeated queries.

---

## Testing, Type Checking & Release (Lab 04)

```bash
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest --cov=findex --cov-report=term-missing
uv build
```

- **Test suite:** Covers Unicode/NFC tokenization, lazy corpus streaming, malformed UTF-8/JSONL recovery, two-pointer merge vs. set oracles (including Hypothesis property-based tests), `Index` dunder protocols (`len`, `in`, `[]`, `iter`, `repr`), `open_index` context manager cleanup, recursive-descent query AST equality, BM25/TF-IDF ranking sanity checks, snippet highlighting, cache hits, and `Typer` CLI commands (`index`, `search --json`, `stats`).
- **Deliberately excluded from coverage:** `if __name__ == "__main__":` module entry guards.

---

## Lab 05: Parallel Indexing, Concurrency, and the GIL

### Machine & Methodology
- **CPU:** AMD Ryzen (AMD64 Family 25 Model 80, 8 logical cores), Windows
- **Corpus:** 1,000 documents (`data/corpus`)
- **Methodology:** 1 warm-up run followed by 3 timed runs per configuration (`time.perf_counter()` for wall-clock time, `time.process_time()` for parent CPU time, peak working-set RSS, and isolated sequential `merge()` time).

### Benchmark Results (Standard CPython 3.14.6 vs. Free-Threaded `3.13.18t`)

| Executor | Workers | Wall (s, median) | CPU (s) | Peak RSS (MB) | Merge (s) | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| serial (`GIL=True`) | 1 | 2.460 | 0.656 | 10.5 | 0.021 | 1.00× |
| threads (`GIL=True`) | 2 | 2.483 | 0.906 | 10.4 | 0.022 | 0.99× |
| threads (`GIL=True`) | 4 | 2.318 | 0.859 | 10.6 | 0.022 | 1.06× |
| threads (`GIL=True`) | 8 | 1.972 | 0.750 | 10.6 | 0.023 | 1.25× |
| processes (`GIL=True`) | 2 | 1.841 | 0.688 | 18.6 | 0.017 | 1.34× |
| processes (`GIL=True`) | 4 | 1.436 | 0.672 | 15.0 | 0.018 | 1.71× |
| processes (`GIL=True`) | 8 | 1.666 | 0.609 | 13.3 | 0.020 | 1.48× |
| serial (`3.13.18t`, `GIL=False`) | 1 | 1.999 | 1.516 | 10.2 | 0.015 | 1.00× |
| threads (`3.13.18t`, `GIL=False`) | 2 | 2.705 | 1.719 | 10.7 | 0.017 | 0.74× |
| threads (`3.13.18t`, `GIL=False`) | 4 | 3.921 | 1.906 | 10.8 | 0.018 | 0.51× |
| threads (`3.13.18t`, `GIL=False`) | 8 | 9.513 | 8.109 | 10.9 | 0.020 | 0.21× |
| processes (`3.13.18t`, `GIL=False`) | 4 | 2.859 | 1.641 | 16.4 | 0.022 | 0.70× |

*Bonus I/O-bound counter-benchmark (reading 1,000 files from disk):*
- Standard Python (`GIL=True`): `0.1561 s` serial vs. `0.0529 s` with 8 threads (**2.95×** speedup).
- Free-threaded `3.13.18t` (`GIL=False`): `0.1165 s` serial vs. `0.0553 s` with 8 threads (**2.11×** speedup).

![Indexing Speedup](docs/lab05_speedup.png)

### Why One Strategy Wins: GIL, Pickling Tax, Amdahl's Law, and Free-Threading

1. **CPU-Bound vs. I/O-Bound & Why Threads Stalled Under the GIL:**
   Indexing in `findex` is predominantly **CPU-bound**: regex tokenization, lowercase normalization, position tracking, and constructing `Posting` tuples execute Python bytecode almost continuously. Under standard CPython's **Global Interpreter Lock (GIL)**, only one thread can execute bytecode at any instant (switching every ~5 ms). Increasing threads from 2 to 8 only adds lock contention and OS context-switching overhead, keeping speedup near `1.0×` (`0.99×–1.25×`). By contrast, on a pure **I/O-bound** disk-read benchmark where OS `read()` syscalls release the GIL, 8 threads overlap wait times and achieve **2.95×** speedup.

2. **Why Processes Won — and What They Cost (Spawn & Pickling Tax):**
   `ProcessPoolExecutor` bypasses the GIL by running independent Python interpreters across separate CPU cores, making `--executor processes` the fastest option (`1.436 s`, **1.71×** at 4 workers) and our new CLI default. Speedup does not reach `4×` on 1,000 small documents because of fixed parallelization costs:
   - **Process startup (`spawn`):** On Windows, each worker starts a fresh Python interpreter and re-imports `findex` before processing its chunk. At 8 workers, spawn/IPC coordination overhead outweighs the gain on a ~2.4 s workload, causing 8 workers (`1.666 s`) to trail 4 workers (`1.436 s`).
   - **Pickling tax & RSS:** Workers receive only compact file paths (`list[Path]`) and pre-assigned `start_doc_id` offsets, but must still serialize (`pickle`) every `PartialIndex` back over a pipe to the parent process, increasing parent RSS (`10.5 MB` → `18.6 MB`).

3. **Amdahl's Law in the Sequential `merge()` Step:**
   Our map-reduce design runs `build_partial()` in parallel and reduces results sequentially via `merge()`. Although `merge()` takes only `~0.017–0.023 s` (~1% of serial time), combined with unparallelizable Windows `spawn` initialization and IPC deserialization it forms the sequential bottleneck described by **Amdahl's law** ($S_{\max} = \frac{1}{(1 - p) + p/N}$), bounding peak speedup on medium-sized corpora.

4. **Free-Threaded Python (`3.13.18t`, PEP 703) & Race Condition Analysis:**
   Running with `sys._is_gil_enabled() == False` immediately exposed a classic data race that the GIL had previously masked:
   - **Observed bug & fix:** In a shared-counter stress test (`8 threads × 250,000 increments = 2,000,000`), standard CPython yielded `2,000,000` because thread switches rarely interleaved inside short bytecode sequences. On `3.13.18t`, true simultaneous execution across cores caused lost read-modify-write updates (`Unsafe = 666,390` — over 66% of updates lost!). Wrapping the critical section in `threading.Lock()` (or isolating worker state in independent `PartialIndex` objects) restored the exact `2,000,000` count.
   - **Experimental 3.13t overhead:** On `3.13.18t`, multi-threaded indexing (`2–8` threads) degrades (`0.74×` → `0.21×`) due to experimental PEP 703 biased reference counting, per-dict critical-section locking, and heap allocator contention when 8 threads simultaneously allocate millions of `Posting` tuples and string keys on Windows.

---

## Lab 06: Asynchronous Web Crawler (`asyncio`)

### Crawling Ethics & Politeness Policy
- **Target & Permission:** Benchmarked against a self-hosted local HTTP mirror (`127.0.0.1`) simulating realistic 30 ms network latency and transient rate limits (`429 Retry-After`), ensuring zero external load and 100% explicit permission.
- **Identification:** Every request sends an honest `User-Agent` header (`findex-crawler/0.6 (+https://github.com/LuckyGodser/findex)`).
- **Politeness Controls:** Per-host `robots.txt` rules cached via `RobotsCache` (`urllib.robotparser`), strict domain allowlist (`allowed_domains`), global and per-host `asyncio.Semaphore` bounds, per-host minimum delay between hits, and a hard `--max-pages` budget.

### Concurrency Benchmark (`max_pages = 200`)

| Concurrency | Pages | Wall (s) | Pages/s | Errors | Peak RSS (MB) |
|---|---:|---:|---:|---:|---:|
| 1 (effectively sequential) | 200 | 9.326 | 21.4 | 0 | 3.1 |
| 5 | 200 | 3.300 | 60.6 | 0 | 3.8 |
| 20 | 200 | 3.283 | 60.9 | 0 | 3.9 |

### Architectural Analysis: Event Loop, Politeness Trade-Offs, and Failure Handling

1. **Why Concurrent Coroutines in One Thread Beat Lab 5's Approach for Crawling:**
   Web crawling is overwhelmingly **I/O-bound**: ~95%+ of wall time is spent waiting for remote sockets to respond. In Lab 5, `ProcessPoolExecutor` paid heavy interpreter `spawn` and IPC pickling costs to parallelize CPU-bound tokenization, while OS threads carried per-thread stack overhead and preemptive context switching. With `asyncio`, a single thread and a single `httpx.AsyncClient` connection pool overlap concurrent socket waits cooperatively—boosting throughput nearly **2.84×** (`21.4` → `60.9 pages/s`) while keeping peak RSS virtually flat (`3.1 MB` → `3.9 MB`). Beyond concurrency 5, throughput plateaus around `~61 pages/s` because the single-origin local `ThreadingHTTPServer` and BFS frontier discovery from one seed URL become the upstream bottleneck.

2. **What Per-Host Limits Cost — and Why They Are Essential:**
   Bounding concurrency per host (`--per-host`) and enforcing a minimum inter-request delay (`--delay`) intentionally throttle throughput below the raw network ceiling when crawling a single domain. Without per-host limits, an async crawler acts as a denial-of-service flood against a single origin server, triggering HTTP `429` bans or exhausting target connection pools. Keeping per-host bounds makes the crawler polite and sustainable on real sites while still overlapping latency across multiple concurrent slots or multiple hosts.

3. **Where the Event Loop Would Have Blocked If Indexing Ran Inline:**
   Because `asyncio` uses cooperative scheduling on a single thread, calling CPU-bound tokenization or `Index.build()` directly inside a worker coroutine (without `await`) would starve the event loop: in-flight sockets would miss reads, timeouts would fire spuriously, and throughput would drop to sequential execution. Instead, `findex crawl` streams each `Page` incrementally to `data/crawl.jsonl` as an `AsyncIterator[Page]`, keeping HTML indexing completely outside the event loop (`findex index data/crawl.jsonl`).

4. **Handled Transient Failure (`HTTP 429` with `Retry-After`):**
   During the crawl, `/page/7` intentionally returned `HTTP 429 Too Many Requests` with `Retry-After: 0.05`. `fetch()` logged the retryable status, respected the `Retry-After` cooldown via `await asyncio.sleep(0.05)` without blocking sibling workers, retried (`attempt 2/4`), and completed all 200 pages with zero errors:
   ```text
   WARNING findex.crawler.fetch: Retryable HTTP 429 for http://127.0.0.1:58037/page/7 (attempt 1/4); sleeping 0.05s
   status=200 bytes=356 elapsed_ms=41.3 attempts=1 url=http://127.0.0.1:58037/page/0
   ```

---

## Lab 07: HTTP Search Service (`FastAPI`, `Uvicorn` & `Docker`)

### API Surface & CLI Entrypoint
- **CLI command:** `uv run findex serve index.bin --host 127.0.0.1 --port 8000`
- **Endpoints:**
  - `GET /` — Interactive browser search UI with instant snippet highlighting, scorer switch (`BM25` / `TF-IDF`), and document inspection modal.
  - `GET /health` — Service liveness, uptime, and loaded index status (`200 OK` / `503` when uninitialized).
  - `GET /stats?top=15` — Document count, total tokens, vocabulary size, average document length, and top-frequency terms.
  - `GET /search?q=...&k=10&scorer=bm25&engine=merge` — Ranked search returning JSON hits, query latency (`elapsed_ms`), and `X-Process-Time-Ms` response header (`400` on invalid boolean syntax, `422` on invalid query parameters).
  - `GET /docs/{doc_id}` — Document metadata and source text retrieval (`404` on unknown `doc_id`).
  - `GET /docs` — Auto-generated OpenAPI / Swagger interactive schema.

### HTTP Latency & Throughput Benchmark (`N = 300` requests/level)

| Concurrency | Requests | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Errors |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 300 | 166.8 | 6.12 | 9.16 | 10.85 | 0 |
| 10 | 300 | 111.6 | 71.64 | 180.62 | 236.45 | 0 |
| 50 | 300 | 73.4 | 414.05 | 1617.88 | 2517.14 | 0 |

### Container Deployment (`Docker`)

```bash
# Build the multi-stage non-root image
docker build -t findex:0.7.0 .

# Run with an existing local index mounted read-only (or omit -v to auto-build the 1,000-doc corpus)
docker run --rm -p 8000:8000 -v "${PWD}/index.bin:/app/data/index.bin:ro" findex:0.7.0

# Or via Docker Compose
docker compose up --build
```

### Architectural Notes: Lifespan, Event-Loop Queueing, and Container Design

1. **Lifespan Index Loading vs. Per-Request Disk I/O:**
   Deserializing `index.bin` (~1.75 MB, 1,000 documents) takes ~210 ms of disk I/O and allocation. Loading the `Index` once inside FastAPI's `@asynccontextmanager` `lifespan` hook keeps postings arrays resident in memory across requests, yielding `6.12 ms` median latency (`166.8 req/s`) at concurrency 1 and cleanly releasing cached properties (`index.close()`) on shutdown.

2. **Cooperative Event Loop Behavior & Tail Latency (`p50` vs. `p99`):**
   `Uvicorn` handles HTTP sockets asynchronously on a single `asyncio` event loop while `search()` performs synchronous in-memory postings intersection and BM25/TF-IDF scoring (~6 ms per query). When concurrency increases from `1` to `10` and `50` against a single worker process, concurrent arrivals queue behind the single event loop thread (Little's Law, $L = \lambda W$), increasing `p50` (`6.12 ms` → `71.64 ms` → `414.05 ms`) and `p99` (`10.85 ms` → `236.45 ms` → `2517.14 ms`) while maintaining `0` dropped requests. In production, CPU-bound search evaluation can be offloaded via `asyncio.to_thread()` or scaled horizontally across multiple Uvicorn worker processes (`--workers N`).

3. **Multi-Stage Non-Root Docker Image:**
   The `Dockerfile` uses a two-stage build (`builder` installs the wheel via `uv` into system site-packages; `runtime` copies only runtime artifacts onto `python:3.12-slim` without build caches), runs as unprivileged user `findex` (`UID 10001`), exposes port `8000`, and defines a native `HEALTHCHECK` against `/health`.
