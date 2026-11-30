# Lab 07 — README Section & Whiteboard Reflection Cheat-Sheet

## 1. Ready-to-Paste Section for `README.md`
*(Replace the placeholder numbers in `[...]` with the actual numbers printed by `scripts/bench_lab07.py`)*

```markdown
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

| Concurrency | Requests | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Errors | Peak RSS (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 300 | [0.0] | [0.00] | [0.00] | [0.00] | 0 | [0.0] |
| 10 | 300 | [0.0] | [0.00] | [0.00] | [0.00] | 0 | [0.0] |
| 50 | 300 | [0.0] | [0.00] | [0.00] | [0.00] | 0 | [0.0] |

### Container Deployment (`Docker`)

```bash
# Build the multi-stage non-root image
docker build -t findex:0.7.0 .

# Run with an existing local index mounted read-only (or omit -v to auto-build the 1,000-doc corpus)
docker run --rm -p 8000:8000 -v "${PWD}/index.bin:/app/data/index.bin:ro" findex:0.7.0

# Or via Docker Compose
docker compose up --build
```

### Architectural Notes: Lifespan, Async vs. CPU Search, and Container Design

1. **Lifespan Index Loading vs. Per-Request Disk I/O:**
   Deserializing `index.bin` (~1.75 MB, 1,000 documents) takes ~210 ms of disk I/O and allocation. Loading the `Index` once inside FastAPI's `@asynccontextmanager` `lifespan` hook keeps postings arrays resident in memory across requests, reducing `/search` latency to sub-millisecond/low-millisecond range and cleanly releasing cached properties (`index.close()`) on shutdown.

2. **Cooperative Event Loop Behavior Under Concurrent Search Load:**
   `Uvicorn` serves HTTP connections asynchronously on a single `asyncio` event loop while `search()` executes fast in-memory postings intersection and BM25 scoring. At moderate concurrency (`1–10`), `p50` latency remains low and throughput scales; at higher concurrency (`50`), queueing behind CPU-bound query evaluation and LRU cache lock contention raises tail latency (`p95`/`p99`). For heavier corpora, CPU-bound `search()` calls can be offloaded via `await asyncio.to_thread(search, ...)` or scaled horizontally across multiple Uvicorn worker processes (`--workers N`).

3. **Multi-Stage Non-Root Docker Image:**
   The `Dockerfile` uses a two-stage build (`builder` installs the wheel via `uv` into system site-packages; `runtime` copies only runtime artifacts onto `python:3.12-slim` without build caches), runs as unprivileged user `findex` (`UID 10001`), exposes port `8000`, and defines a native `HEALTHCHECK` against `/health`.
```

---

## 2. Whiteboard Reflection Cheat-Sheet (5-Minute Defense)

1. **ASGI vs. WSGI — why FastAPI + Uvicorn uses ASGI:**
   - **WSGI** is synchronous (`environ, start_response` callable): one request occupies a worker thread until completion, making concurrent I/O or streaming slow without many threads.
   - **ASGI** (`async def app(scope, receive, send)`) is native to `asyncio`: Uvicorn handles thousands of concurrent keep-alive sockets on one event loop and supports WebSockets, HTTP/2, and lifespan startup/shutdown hooks.
2. **Why load the index in `lifespan` instead of inside each `/search` route?**
   - Loading `index.bin` per request would pay ~210 ms of disk read and deserialization on every query (capping throughput at <5 req/s) and thrash RAM/GC. `lifespan` loads the read-only `Index` once at startup before accepting traffic and closes it deterministically on `SIGTERM`.
3. **Why is `GET /search` safe across concurrent requests without a lock?**
   - Once loaded in `lifespan`, `Index` is treated as **immutable** during query execution (`search()` only reads postings and `DocMeta`). Because there are no concurrent writes, multiple requests can query the index safely without data races. (Note: `@functools.lru_cache` on query parsing is thread-safe in CPython.)
4. **What happens to `p95`/`p99` tail latency when concurrency jumps from 1 to 50?**
   - Because `search()` is brief CPU work running on the event loop thread, 50 simultaneous arrivals form a FIFO queue in the event loop: request #1 finishes in ~1 ms, while request #50 waits for #1..#49 ahead of it (`p99` grows roughly linearly with queue depth), even though `p50` stays small.
5. **Difference between HTTP `400`, `404`, `422`, and `503` in our API:**
   - `400 Bad Request`: syntactically valid query parameter string, but invalid boolean query grammar (`QuerySyntaxError`, e.g., `AND OR`) or phrase query on a positionless index.
   - `404 Not Found`: requested `/docs/{doc_id}` does not exist in `Index`.
   - `422 Unprocessable Entity`: Pydantic/FastAPI schema validation failure (e.g., `k=0`, `k=500`, `scorer="unknown"`, or missing `q`).
   - `503 Service Unavailable`: server started without a valid `index.bin` loaded.
6. **Why use a multi-stage `Dockerfile` and a non-root `USER`?**
   - **Multi-stage build** keeps `uv` caches, build metadata, tests, and dev tools out of the final image—shrinking image size and attack surface.
   - **Non-root `USER findex` (`UID 10001`)** follows least privilege: even if an application vulnerability were exploited, the attacker does not have `root` inside the container.
7. **How would you scale `findex` horizontally in production?**
   - Because `findex` serves a read-only `index.bin` with no mutable per-session state on the server, it is **stateless**: you can run multiple replicas behind a reverse proxy / load balancer (Nginx, Traefik, Kubernetes Service) mounting the same immutable `index.bin` volume or baking `index.bin` into an immutable artifact image.
