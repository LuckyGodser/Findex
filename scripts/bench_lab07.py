"""Benchmark FastAPI + Uvicorn HTTP search latency (p50/p95/p99) and throughput."""

from __future__ import annotations

import asyncio
import os
import socket
import statistics
import sys
import threading
import time
from pathlib import Path

import httpx
import uvicorn

from findex.corpus import iter_documents
from findex.index import Index
from findex.store import save

QUERIES = [
    ("turbofan AND compressor", "bm25"),
    ('"fly-by-wire" airspeed', "bm25"),
    ("coroutines OR asyncio", "tfidf"),
    ("stall OR surge NOT hydraulic", "bm25"),
    ("diagnostics", "bm25"),
    ("avionics telemetry", "tfidf"),
]


def _peak_rss_mb() -> float:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(ProcessMemoryCounters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return counters.PeakWorkingSetSize / (1024 * 1024)
        return 0.0

    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024.0


def _ensure_index(index_path: Path, corpus_dir: Path) -> None:
    if index_path.exists():
        return
    if not corpus_dir.exists():
        raise FileNotFoundError(
            f"Corpus not found at {corpus_dir}. Run scripts/make_corpus.py first."
        )
    ix = Index.build(iter_documents(corpus_dir), store_positions=True)
    save(ix, index_path, fmt="binary")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(round((pct / 100.0) * (len(sorted_vals) - 1))))
    return sorted_vals[idx]


async def _run_load(
    base_url: str,
    *,
    concurrency: int,
    total_requests: int,
) -> tuple[float, float, float, float, int]:
    sem = asyncio.Semaphore(concurrency)
    latencies_ms: list[float] = []
    errors = 0

    limits = httpx.Limits(
        max_connections=max(20, concurrency * 2),
        max_keepalive_connections=max(10, concurrency),
    )
    async with httpx.AsyncClient(base_url=base_url, limits=limits, timeout=10.0) as client:

        async def _one_req(i: int) -> None:
            nonlocal errors
            q, scorer = QUERIES[i % len(QUERIES)]
            async with sem:
                t0 = time.perf_counter()
                resp = await client.get("/search", params={"q": q, "k": 10, "scorer": scorer})
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code != 200:
                    errors += 1
                latencies_ms.append(dt_ms)

        t_start = time.perf_counter()
        await asyncio.gather(*(_one_req(i) for i in range(total_requests)))
        total_s = max(1e-6, time.perf_counter() - t_start)

    latencies_ms.sort()
    rps = total_requests / total_s
    p50 = _percentile(latencies_ms, 50.0)
    p95 = _percentile(latencies_ms, 95.0)
    p99 = _percentile(latencies_ms, 99.0)
    return rps, p50, p95, p99, errors


def main() -> None:
    index_path = Path("index.bin")
    corpus_dir = Path("data/corpus") if Path("data/corpus").exists() else Path("data")
    _ensure_index(index_path, corpus_dir)
    os.environ["FINDEX_INDEX_PATH"] = str(index_path.resolve())

    port = _find_free_port()
    config = uvicorn.Config(
        "findex.api:app",
        host="127.0.0.1",
        port=port,
        log_level="warning",
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(50):
            try:
                r = httpx.get(f"{base_url}/health", timeout=1.0)
                if r.status_code == 200 and r.json().get("index_loaded"):
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.05)

        # Warm-up
        asyncio.run(_run_load(base_url, concurrency=5, total_requests=30))

        total_requests = 300
        print(f"Target: Live Uvicorn server ({base_url}), N={total_requests} requests/level\n")
        print(
            "| Concurrency | Requests | Throughput (req/s) | "
            "p50 (ms) | p95 (ms) | p99 (ms) | Errors | Peak RSS (MB) |"
        )
        print("|---|---:|---:|---:|---:|---:|---:|---:|")

        for conc in (1, 10, 50):
            runs = [
                asyncio.run(
                    _run_load(base_url, concurrency=conc, total_requests=total_requests)
                )
                for _ in range(3)
            ]
            med_rps = statistics.median(r[0] for r in runs)
            med_p50 = statistics.median(r[1] for r in runs)
            med_p95 = statistics.median(r[2] for r in runs)
            med_p99 = statistics.median(r[3] for r in runs)
            med_err = int(statistics.median(r[4] for r in runs))
            rss_mb = _peak_rss_mb()
            print(
                f"| {conc} | {total_requests} | {med_rps:.1f} | "
                f"{med_p50:.2f} | {med_p95:.2f} | {med_p99:.2f} | {med_err} | {rss_mb:.1f} |"
            )
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


if __name__ == "__main__":
    main()
