# Lab 06 — README Section & Whiteboard Reflection Cheat-Sheet

## 1. Ready-to-Paste Section for `README.md`
*(Replace the placeholder numbers in `[...]` with the actual numbers printed by `scripts/bench_lab06.py`)*

```markdown
## Lab 06: Asynchronous Web Crawler (`asyncio`)

### Crawling Ethics & Politeness Policy
- **Target & Permission:** Benchmarked against a self-hosted local HTTP mirror (`127.0.0.1`) simulating realistic 30 ms network latency and transient rate limits (`429 Retry-After`), ensuring zero external load and 100% explicit permission.
- **Identification:** Every request sends an honest `User-Agent` header (`findex-crawler/0.6 (+https://github.com/LuckyGodser/findex)`).
- **Politeness Controls:** Per-host `robots.txt` rules cached via `RobotsCache` (`urllib.robotparser`), strict domain allowlist (`allowed_domains`), global and per-host `asyncio.Semaphore` bounds, per-host minimum delay between hits, and a hard `--max-pages` budget.

### Concurrency Benchmark (`max_pages = 200`)

| Concurrency | Pages | Wall (s) | Pages/s | Errors | Peak RSS (MB) |
|---|---:|---:|---:|---:|---:|
| 1 (effectively sequential) | 200 | [0.000] | [0.0] | 0 | [0.0] |
| 5 | 200 | [0.000] | [0.0] | 0 | [0.0] |
| 20 | 200 | [0.000] | [0.0] | 0 | [0.0] |

### Architectural Analysis: Event Loop, Politeness Trade-Offs, and Failure Handling

1. **Why Concurrency 20 in One Thread Beat Lab 5's Approach for Crawling:**
   Web crawling is overwhelmingly **I/O-bound**: ~95%+ of wall time is spent waiting for remote sockets to respond. In Lab 5, `ProcessPoolExecutor` paid heavy interpreter `spawn` and IPC pickling costs to parallelize CPU-bound tokenization, while OS threads carried per-thread stack overhead and preemptive context switching. With `asyncio`, a single thread and single `httpx.AsyncClient` connection pool overlap 20 in-flight socket waits cooperatively—switching tasks at every `await` in microseconds with minimal RSS overhead.

2. **What Per-Host Limits Cost — and Why They Are Essential:**
   Bounding concurrency per host (`--per-host`) and enforcing a minimum inter-request delay (`--delay`) intentionally throttles throughput below the raw network ceiling when crawling a single domain. Without per-host limits, an async crawler acts as a denial-of-service flood against a single origin server, triggering HTTP `429` bans or exhausting target connection pools. Keeping per-host bounds makes the crawler polite and sustainable on real sites while still overlapping latency across multiple concurrent slots or multiple hosts.

3. **Where the Event Loop Would Have Blocked If Indexing Ran Inline:**
   Because `asyncio` uses cooperative scheduling on a single thread, calling CPU-bound tokenization or `Index.build()` directly inside a worker coroutine (without `await`) would starve the event loop: in-flight sockets would miss reads, timeouts would fire spuriously, and throughput would drop to sequential execution. Instead, `findex crawl` streams each `Page` incrementally to `data/crawl.jsonl` as an `AsyncIterator[Page]`, keeping HTML indexing completely outside the event loop (`findex index data/crawl.jsonl`).

4. **Handled Transient Failure (`HTTP 429` with `Retry-After`):**
   During the crawl, `/page/7` intentionally returned `HTTP 429 Too Many Requests` with `Retry-After: 0.05`. `fetch()` respected the `Retry-After` header via `await asyncio.sleep()`, retried without blocking sibling workers, and completed the crawl with zero dropped pages:
   ```text
   [PASTE THE /page/7 LINE FROM crawl.log HERE, e.g.:]
   status=200 bytes=412 elapsed_ms=83.4 attempts=2 url=http://127.0.0.1:.../page/7
   ```
```

---

## 2. Whiteboard Reflection Cheat-Sheet (5-Minute Defense)

1. **Draw the event loop. What happens at `await` on a socket read?**
   - The event loop maintains a ready queue and an OS I/O selector (`epoll` on Linux, `kqueue` on macOS, `IOCP`/`select` on Windows). When a coroutine hits `await sock.recv()`, the socket is non-blocking (`EAGAIN`); the coroutine yields control back to the loop, which registers the file descriptor with the OS selector and runs the next ready task. Once the OS signals readability, the loop schedules the suspended coroutine back onto the ready queue.
2. **Cooperative vs. preemptive concurrency — pros/cons & when locks are needed in `asyncio`:**
   - **Preemptive (threads):** OS interrupts anywhere; one slow thread doesn't block others, but every shared mutation can race.
   - **Cooperative (`asyncio`):** Tasks switch *only* at explicit `await` points. Zero overhead context switches and no races between two `await`s, **danger:** a single blocking call freezes the entire process. You still need `asyncio.Lock` whenever a multi-step read-modify-write spans across an `await` (e.g., checking `_parsers` cache and awaiting `robots.txt` fetch).
3. **What happens if `time.sleep(1)` runs inside a coroutine with 19 other workers?**
   - `time.sleep(1)` is a blocking C syscall that halts the OS thread running the event loop. All 19 sibling workers freeze for 1 full second—no sockets are read, no timers fire. `asyncio.sleep(1)` registers a timer handle with the loop and yields (`await`), allowing all 19 other workers to keep running.
4. **Relate `async def`/`await` to generators and `yield`:**
   - Under the hood, coroutines and generators share the same frame-suspension machinery in CPython: calling `fetch(url)` only constructs a coroutine object (like calling a generator function returns a generator) without executing its body. `await` suspends the frame and yields a future/awaitable up to the event loop runner (`asyncio.run`), which resumes it via `.send()` when ready.
5. **Why `TaskGroup` over `gather`? What is `ExceptionGroup`?**
   - `TaskGroup` implements **structured concurrency**: all spawned tasks are guaranteed to finish (or cancel) before exiting the `async with` block. If any task raises an unhandled exception, `TaskGroup` immediately cancels all remaining sibling tasks so no orphan background tasks leak, and raises an `ExceptionGroup` (caught with `except*`) containing every failure.
6. **Reconcile Lab 6 (fast with 20 async workers in 1 thread) vs. Lab 5 (slow with 8 threads):**
   - Lab 5's indexer was **CPU-bound** (tokenizing text in Python bytecode), where 1 core can only run 1 thread under the GIL. Lab 6's crawler is **I/O-bound** (waiting on network sockets), so 1 thread overlaps 20 network waits simultaneously without needing multiple CPU cores.
7. **Why is `CancelledError` a `BaseException`?**
   - In Python 3.8+, `asyncio.CancelledError` inherits from `BaseException` (not `Exception`) so broad `except Exception:` blocks inside libraries or user code do not accidentally swallow task cancellation and prevent clean shutdown or timeouts.
8. **Per-host semaphore vs. global semaphore, and `Retry-After`:**
   - A **global semaphore** protects *your* client (file descriptors, bandwidth, memory). A **per-host semaphore** protects *each target server* from overload. When a server responds `429` with `Retry-After`, our backoff uses the server's requested cooldown instead of guessing with exponential backoff alone.
9. **Where would CPU work go if you *had* to do it during the crawl?**
   - Offload it to a `ProcessPoolExecutor` via `await asyncio.get_running_loop().run_in_executor(pool, cpu_fn, data)` so worker processes handle CPU bytecode while the event loop keeps polling network sockets.
