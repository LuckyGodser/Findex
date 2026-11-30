"""Benchmark async crawler at concurrency 1, 5, 20 against a local HTTP mirror."""

from __future__ import annotations

import asyncio
import json
import statistics
import sys
import threading
import time
import tracemalloc
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from findex.corpus import iter_documents
from findex.crawler.crawl import CrawlStats, crawl
from findex.crawler.fetch import CrawlLogRecord, write_crawl_log
from findex.index import Index
from findex.search import search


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


class _MirrorHandler(BaseHTTPRequestHandler):
    """Local HTTP mirror with simulated network latency and a transient 429 fault."""

    total_pages: int = 260
    latency_s: float = 0.03
    fault_counts: dict[str, int] = {}
    fault_lock = threading.Lock()

    def log_message(self, format: str, *args: object) -> None:
        return

    def do_GET(self) -> None:
        if self.path == "/robots.txt":
            body = b"User-agent: *\nDisallow: /admin/\nAllow: /\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        time.sleep(self.latency_s)

        if self.path == "/page/7":
            with self.fault_lock:
                seen_n = self.fault_counts.get(self.path, 0)
                self.fault_counts[self.path] = seen_n + 1
            if seen_n == 0:
                msg = b"Too Many Requests"
                self.send_response(429)
                self.send_header("Retry-After", "0.05")
                self.send_header("Content-Length", str(len(msg)))
                self.end_headers()
                self.wfile.write(msg)
                return

        page_idx = 0
        if self.path.startswith("/page/"):
            try:
                page_idx = int(self.path.split("/")[-1])
            except ValueError:
                self.send_error(404)
                return

        if page_idx < 0 or page_idx >= self.total_pages:
            self.send_error(404)
            return

        next_links = [
            f"<a href='/page/{(page_idx + step) % self.total_pages}'>Link {step}</a>"
            for step in (1, 2, 3, 5)
        ]
        html = (
            f"<html><head><title>Async Mirror Doc {page_idx}</title></head><body>"
            f"<h1>Document {page_idx}: Event Loop, Coroutines &amp; Search</h1>"
            f"<p>Page {page_idx} covers asyncio TaskGroup, semaphores, rate limiting, "
            f"and inverted index retrieval pipelines in Python.</p>"
            f"{''.join(next_links)}</body></html>"
        ).encode("utf-8")

        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html)))
        self.end_headers()
        self.wfile.write(html)


async def _crawl_once(
    seed_url: str,
    *,
    max_pages: int,
    concurrency: int,
    out_jsonl: Path,
) -> tuple[int, float, float, int, float, list[CrawlLogRecord]]:
    _MirrorHandler.fault_counts.clear()
    stats = CrawlStats()
    records: list[CrawlLogRecord] = []

    tracemalloc.start()
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as handle:
        async for page in crawl(
            [seed_url],
            max_pages=max_pages,
            concurrency=concurrency,
            per_host=concurrency,
            min_delay=0.0,
            stats=stats,
            log_records=records,
        ):
            handle.write(
                json.dumps(
                    {
                        "url": page.url,
                        "title": page.title,
                        "text": page.text,
                        "fetched_at": page.fetched_at,
                    }
                )
                + "\n"
            )

    wall_s = stats.elapsed_s
    _, py_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_mb = max(_peak_rss_mb(), py_peak / (1024 * 1024))
    return stats.pages_fetched, wall_s, stats.pages_per_sec, stats.errors, rss_mb, records


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MirrorHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    seed_url = f"http://127.0.0.1:{port}/page/0"
    max_pages = 200
    out_jsonl = Path("data/crawl.jsonl")
    log_path = Path("crawl.log")

    try:
        # Warm-up
        asyncio.run(
            _crawl_once(seed_url, max_pages=15, concurrency=5, out_jsonl=out_jsonl),
            debug=True,
        )

        print(f"Target: Local HTTP mirror ({seed_url}), max_pages={max_pages}, RTT=30ms\n")
        print("| Concurrency | Pages | Wall (s) | Pages/s | Errors | Peak RSS (MB) |")
        print("|---|---:|---:|---:|---:|---:|")

        sample_records: list[CrawlLogRecord] = []
        for conc in (1, 5, 20):
            runs = [
                asyncio.run(
                    _crawl_once(
                        seed_url,
                        max_pages=max_pages,
                        concurrency=conc,
                        out_jsonl=out_jsonl,
                    )
                )
                for _ in range(3)
            ]
            med_pages = int(statistics.median(r[0] for r in runs))
            med_wall = statistics.median(r[1] for r in runs)
            med_pps = statistics.median(r[2] for r in runs)
            med_err = int(statistics.median(r[3] for r in runs))
            med_rss = statistics.median(r[4] for r in runs)
            label = "1 (effectively sequential)" if conc == 1 else str(conc)
            print(
                f"| {label} | {med_pages} | {med_wall:.3f} | "
                f"{med_pps:.1f} | {med_err} | {med_rss:.1f} |"
            )
            if conc == 20:
                sample_records = runs[-1][5]

        write_crawl_log(log_path, sample_records)

        ix = Index.build(iter_documents(out_jsonl), store_positions=True)
        hits = search(ix, "TaskGroup semaphores")
        print(
            f"\nIndexed {ix.num_docs} crawled pages ({len(ix)} terms); "
            f"top hit for 'TaskGroup semaphores': {hits[0].title!r}"
        )

        print("\nSample crawl.log lines (including handled HTTP 429 retry on /page/7):")
        for rec in sample_records[:10]:
            if rec.attempts > 1 or "/page/0" in rec.url or "/page/7" in rec.url:
                print(" ", rec.format_line())
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
