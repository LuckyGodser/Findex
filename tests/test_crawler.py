"""Offline async crawler tests using httpx.MockTransport (no live network)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx

from findex.corpus import iter_documents
from findex.crawler.crawl import CrawlStats, canonicalize_url, crawl
from findex.crawler.fetch import CrawlLogRecord, fetch, parse_retry_after
from findex.crawler.robots import RobotsCache
from findex.index import Index
from findex.search import search


def test_canonicalize_url_normalization() -> None:
    assert (
        canonicalize_url("HTTPS://Example.COM:443/docs/api/?b=2&a=1#section-2")
        == "https://example.com/docs/api?a=1&b=2"
    )
    assert canonicalize_url("http://example.com:80/guide/") == "http://example.com/guide"
    assert canonicalize_url("mailto:admin@example.com") is None
    assert canonicalize_url("/img/logo.png", base_url="https://example.com/") is None


def test_fetch_retries_429_and_honors_retry_after() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls < 3:
            return httpx.Response(429, headers={"Retry-After": "0.01"}, text="rate limited")
        return httpx.Response(200, text="<html><body>ok</body></html>")

    async def _run() -> None:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            res = await fetch(client, "https://example.com/page", base_delay=0.01)
            assert res.ok
            assert res.status == 200
            assert res.attempts == 3
            assert calls == 3

    asyncio.run(_run())


def test_fetch_does_not_retry_404() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(404, text="not found")

    async def _run() -> None:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            res = await fetch(client, "https://example.com/missing", max_retries=3)
            assert not res.ok
            assert res.status == 404
            assert res.attempts == 1
            assert calls == 1

    asyncio.run(_run())


def test_fetch_retries_503_with_backoff() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503, text="unavailable")
        return httpx.Response(200, text="recovered")

    async def _run() -> None:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            res = await fetch(
                client,
                "https://example.com/flaky",
                base_delay=0.005,
                jitter_fn=lambda a, b: 0.0,
            )
            assert res.ok
            assert res.attempts == 2

    asyncio.run(_run())


def test_parse_retry_after() -> None:
    assert parse_retry_after("2.5") == 2.5
    assert parse_retry_after(None) is None
    assert parse_retry_after("invalid-date") is None


def test_robots_cache_fetches_once_and_enforces_rules() -> None:
    robots_hits = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal robots_hits
        if request.url.path == "/robots.txt":
            robots_hits += 1
            return httpx.Response(
                200,
                text="User-agent: *\nDisallow: /private/\nAllow: /\n",
            )
        return httpx.Response(200, text="ok")

    async def _run() -> None:
        cache = RobotsCache()
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            assert await cache.allowed(client, "https://docs.example.org/public/intro")
            assert not await cache.allowed(client, "https://docs.example.org/private/secret")
            assert await cache.allowed(client, "https://docs.example.org/public/guide")
            assert robots_hits == 1

    asyncio.run(_run())


def test_crawl_frontier_dedup_robots_max_pages_and_jsonl_indexing(tmp_path: Path) -> None:
    site: dict[str, str] = {
        "/robots.txt": "User-agent: *\nDisallow: /secret\n",
        "/": (
            "<html><head><title>Home</title></head><body>"
            "<a href='/p1#top'>P1</a><a href='/p1/'>P1 dup</a>"
            "<a href='/secret'>Secret</a><a href='https://outside.org/x'>External</a>"
            "<h1>Asynchronous Event Loop</h1></body></html>"
        ),
        "/p1": (
            "<html><head><title>Coroutines</title></head><body>"
            "<a href='/p2'>P2</a><a href='/'>Back</a>"
            "<p>TaskGroup structured concurrency in Python.</p></body></html>"
        ),
        "/p2": (
            "<html><head><title>Semaphores</title></head><body>"
            "<a href='/p3'>P3</a>"
            "<p>Per-host rate limiting protects upstream servers.</p></body></html>"
        ),
        "/p3": (
            "<html><head><title>Extra</title></head><body>"
            "<p>Should not be fetched when max_pages=3.</p></body></html>"
        ),
        "/secret": "<html><body>Top secret</body></html>",
    }
    fetched_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path != "/robots.txt":
            fetched_paths.append(path)
        body = site.get(path)
        if body is None:
            return httpx.Response(404, text="not found")
        return httpx.Response(200, text=body)

    async def _run() -> Path:
        jsonl_path = tmp_path / "crawled.jsonl"
        stats = CrawlStats()
        records: list[CrawlLogRecord] = []
        transport = httpx.MockTransport(handler)

        with jsonl_path.open("w", encoding="utf-8") as handle:
            async with httpx.AsyncClient(transport=transport) as client:
                async for page in crawl(
                    ["https://example.org/"],
                    max_pages=3,
                    concurrency=4,
                    per_host=2,
                    min_delay=0.0,
                    client=client,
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

        assert stats.pages_fetched == 3
        assert "/secret" not in fetched_paths
        assert len(fetched_paths) == len(set(fetched_paths))
        assert any(r.status == 999 and "/secret" in r.url for r in records)
        return jsonl_path

    out_jsonl = asyncio.run(_run(), debug=True)
    docs = list(iter_documents(out_jsonl))
    assert len(docs) == 3

    ix = Index.build(docs, store_positions=True)
    hits = search(ix, "structured concurrency")
    assert hits
    assert hits[0].title == "Coroutines"
