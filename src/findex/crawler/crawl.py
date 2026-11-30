"""Structured-concurrency async web crawler using TaskGroup, Queue, and Semaphores."""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from html.parser import HTMLParser
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

import httpx

from findex.crawler.fetch import USER_AGENT, CrawlLogRecord, fetch
from findex.crawler.robots import RobotsCache

SKIP_SCHEMES = frozenset({"mailto", "javascript", "tel", "data"})
SKIP_EXTENSIONS = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".svg",
        ".webp",
        ".ico",
        ".pdf",
        ".zip",
        ".gz",
        ".tar",
        ".mp4",
        ".mp3",
        ".css",
        ".js",
    }
)


@dataclass(frozen=True, slots=True)
class Page:
    """Extracted document produced by the crawler."""

    url: str
    title: str
    text: str
    fetched_at: str


@dataclass(slots=True)
class CrawlStats:
    """Live telemetry counters updated by crawler workers."""

    started_at: float = field(default_factory=time.perf_counter)
    pages_fetched: int = 0
    errors: int = 0
    in_flight: int = 0
    queue_depth: int = 0
    bytes_downloaded: int = 0

    @property
    def elapsed_s(self) -> float:
        return max(1e-6, time.perf_counter() - self.started_at)

    @property
    def pages_per_sec(self) -> float:
        return self.pages_fetched / self.elapsed_s


def canonicalize_url(raw_url: str, *, base_url: str | None = None) -> str | None:
    """Normalize a URL (lowercase scheme/host, strip fragment, sort query, clean trailing slash)."""
    joined = urljoin(base_url, raw_url.strip()) if base_url else raw_url.strip()
    if not joined:
        return None
    parts = urlsplit(joined)
    scheme = parts.scheme.lower()
    if scheme not in {"http", "https"} or scheme in SKIP_SCHEMES:
        return None
    host = parts.netloc.lower()
    if not host:
        return None

    if host.endswith(":80") and scheme == "http":
        host = host[:-3]
    elif host.endswith(":443") and scheme == "https":
        host = host[:-4]

    path = parts.path or "/"
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")

    lower_path = path.lower()
    if any(lower_path.endswith(ext) for ext in SKIP_EXTENSIONS):
        return None

    sorted_query = urlencode(sorted(parse_qsl(parts.query, keep_blank_values=True)))
    return urlunsplit((scheme, host, path, sorted_query, ""))


class _PageExtractor(HTMLParser):
    """Stdlib HTML parser extracting title, visible text, and anchor hrefs."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.links: list[str] = []
        self._title_parts: list[str] = []
        self._text_parts: list[str] = []
        self._in_title = False
        self._ignored_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in {"script", "style", "noscript"}:
            self._ignored_depth += 1
        elif t == "title":
            self._in_title = True
        elif t == "a":
            for attr_name, attr_val in attrs:
                if attr_name.lower() == "href" and attr_val:
                    self.links.append(attr_val)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in {"script", "style", "noscript"} and self._ignored_depth > 0:
            self._ignored_depth -= 1
        elif t == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._ignored_depth > 0:
            return
        cleaned = " ".join(data.split())
        if not cleaned:
            return
        if self._in_title:
            self._title_parts.append(cleaned)
        else:
            self._text_parts.append(cleaned)

    @property
    def title(self) -> str:
        return " ".join(self._title_parts).strip()

    @property
    def text(self) -> str:
        return " ".join(self._text_parts).strip()


def extract_links_and_text(html: str, base_url: str) -> tuple[list[str], str, str]:
    """Extract canonical outgoing URLs, page title, and clean body text from HTML."""
    parser = _PageExtractor()
    parser.feed(html)
    parser.close()

    canonical_links: list[str] = []
    for raw_href in parser.links:
        canon = canonicalize_url(raw_href, base_url=base_url)
        if canon is not None:
            canonical_links.append(canon)
    return canonical_links, parser.title, parser.text


def _host_allowed(url: str, allowed_domains: frozenset[str]) -> bool:
    if not allowed_domains:
        return True
    host = urlsplit(url).hostname or ""
    host = host.lower()
    return any(host == dom or host.endswith(f".{dom}") for dom in allowed_domains)


class _PerHostRateLimiter:
    """Enforce a minimum delay between consecutive requests to the same host."""

    def __init__(self, min_delay: float) -> None:
        self._min_delay = max(0.0, min_delay)
        self._locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._next_allowed: dict[str, float] = defaultdict(float)

    async def wait(self, host: str) -> None:
        if self._min_delay <= 0.0:
            return
        async with self._locks[host]:
            now = time.monotonic()
            scheduled = self._next_allowed[host]
            if scheduled > now:
                await asyncio.sleep(scheduled - now)
                now = time.monotonic()
            self._next_allowed[host] = now + self._min_delay


async def crawl(
    seeds: Sequence[str],
    *,
    max_pages: int = 200,
    concurrency: int = 10,
    per_host: int = 2,
    allowed_domains: Sequence[str] | None = None,
    min_delay: float = 0.1,
    timeout: float = 10.0,
    max_retries: int = 3,
    client: httpx.AsyncClient | None = None,
    stats: CrawlStats | None = None,
    log_records: list[CrawlLogRecord] | None = None,
) -> AsyncIterator[Page]:
    """Async generator yielding `Page` objects politely up to `max_pages`."""
    if max_pages <= 0:
        return

    canon_seeds: list[str] = []
    for raw_seed in seeds:
        c = canonicalize_url(raw_seed)
        if c is not None:
            canon_seeds.append(c)
    if not canon_seeds:
        return

    if allowed_domains is None:
        domain_set = frozenset(
            (urlsplit(s).hostname or "").lower() for s in canon_seeds if urlsplit(s).hostname
        )
    else:
        domain_set = frozenset(d.lower().lstrip(".") for d in allowed_domains if d.strip())

    frontier: asyncio.Queue[str] = asyncio.Queue()
    seen: set[str] = set()
    for seed in canon_seeds:
        if seed not in seen and _host_allowed(seed, domain_set):
            seen.add(seed)
            frontier.put_nowait(seed)

    if frontier.empty():
        return

    crawl_stats = stats if stats is not None else CrawlStats()
    crawl_stats.queue_depth = frontier.qsize()
    records_sink = log_records if log_records is not None else []

    global_sem = asyncio.Semaphore(max(1, concurrency))
    host_sems: dict[str, asyncio.Semaphore] = defaultdict(
        lambda: asyncio.Semaphore(max(1, per_host))
    )
    rate_limiter = _PerHostRateLimiter(min_delay=min_delay)
    robots = RobotsCache()

    out_queue: asyncio.Queue[Page | None] = asyncio.Queue()
    stop_event = asyncio.Event()
    budget_lock = asyncio.Lock()
    reserved_pages = 0

    owns_client = client is None
    http_client = (
        client
        if client is not None
        else httpx.AsyncClient(
            headers={"User-Agent": USER_AGENT},
            limits=httpx.Limits(
                max_connections=max(20, concurrency * 2),
                max_keepalive_connections=max(10, concurrency),
            ),
        )
    )

    async def _worker() -> None:
        nonlocal reserved_pages
        while not stop_event.is_set():
            try:
                url = await asyncio.wait_for(frontier.get(), timeout=0.05)
            except TimeoutError:
                if frontier.empty() and crawl_stats.in_flight == 0:
                    return
                continue

            crawl_stats.queue_depth = frontier.qsize()
            try:
                if stop_event.is_set():
                    continue

                if not await robots.allowed(http_client, url):
                    records_sink.append(
                        CrawlLogRecord(
                            url=url,
                            status=999,
                            num_bytes=0,
                            elapsed_ms=0.0,
                            attempts=0,
                            error="Disallowed by robots.txt",
                        )
                    )
                    continue

                async with budget_lock:
                    if reserved_pages >= max_pages:
                        stop_event.set()
                        continue
                    reserved_pages += 1

                host = (urlsplit(url).hostname or "").lower()
                async with global_sem, host_sems[host]:
                    await rate_limiter.wait(host)
                    crawl_stats.in_flight += 1
                    try:
                        res = await fetch(
                            http_client,
                            url,
                            timeout=timeout,
                            max_retries=max_retries,
                        )
                    finally:
                        crawl_stats.in_flight -= 1

                records_sink.append(
                    CrawlLogRecord(
                        url=res.url,
                        status=res.status,
                        num_bytes=res.num_bytes,
                        elapsed_ms=res.elapsed_ms,
                        attempts=res.attempts,
                        error=res.error,
                    )
                )

                if not res.ok:
                    crawl_stats.errors += 1
                    async with budget_lock:
                        reserved_pages -= 1
                    continue

                links, title, text = extract_links_and_text(res.text, res.final_url)
                page = Page(
                    url=res.final_url,
                    title=title or res.final_url,
                    text=text,
                    fetched_at=datetime.now(UTC).isoformat(),
                )
                crawl_stats.pages_fetched += 1
                crawl_stats.bytes_downloaded += res.num_bytes
                await out_queue.put(page)

                if crawl_stats.pages_fetched >= max_pages:
                    stop_event.set()
                    continue

                for link in links:
                    if (
                        link not in seen
                        and _host_allowed(link, domain_set)
                        and len(seen) < max_pages * 5
                    ):
                        seen.add(link)
                        frontier.put_nowait(link)
                crawl_stats.queue_depth = frontier.qsize()
            finally:
                frontier.task_done()
                crawl_stats.queue_depth = frontier.qsize()

    async def _run_pool() -> None:
        try:
            async with asyncio.TaskGroup() as tg:
                for _ in range(max(1, concurrency)):
                    tg.create_task(_worker())
        finally:
            await out_queue.put(None)

    runner_task = asyncio.create_task(_run_pool())
    try:
        while True:
            item = await out_queue.get()
            if item is None:
                break
            yield item
    finally:
        stop_event.set()
        if not runner_task.done():
            runner_task.cancel()
        await asyncio.gather(runner_task, return_exceptions=True)
        if owns_client:
            await http_client.aclose()
