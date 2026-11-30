"""Per-host robots.txt fetching and caching."""

from __future__ import annotations

import asyncio
import logging
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import httpx

from findex.crawler.fetch import USER_AGENT

log = logging.getLogger(__name__)


class RobotsCache:
    """Async per-host `robots.txt` cache backed by `urllib.robotparser`."""

    def __init__(self, user_agent: str = USER_AGENT, *, timeout: float = 5.0) -> None:
        self._user_agent = user_agent
        self._timeout = timeout
        self._parsers: dict[str, RobotFileParser | None] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    def _get_lock(self, origin: str) -> asyncio.Lock:
        lock = self._locks.get(origin)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[origin] = lock
        return lock

    async def _load_parser(self, client: httpx.AsyncClient, origin: str) -> RobotFileParser | None:
        robots_url = f"{origin}/robots.txt"
        try:
            async with asyncio.timeout(self._timeout):
                resp = await client.get(
                    robots_url,
                    headers={"User-Agent": self._user_agent},
                    follow_redirects=True,
                )
        except (TimeoutError, httpx.HTTPError) as exc:
            log.debug("Failed to fetch %s (%s); defaulting to allow", robots_url, exc)
            return None

        if resp.status_code == 200:
            parser = RobotFileParser()
            parser.set_url(robots_url)
            parser.parse(resp.text.splitlines())
            return parser

        if resp.status_code in {401, 403}:
            parser = RobotFileParser()
            parser.set_url(robots_url)
            parser.parse(["User-agent: *", "Disallow: /"])
            return parser

        return None

    async def allowed(self, client: httpx.AsyncClient, url: str) -> bool:
        """Return True if `url` is permitted by the host's `robots.txt`."""
        parts = urlsplit(url)
        if not parts.scheme or not parts.netloc:
            return False
        origin = f"{parts.scheme.lower()}://{parts.netloc.lower()}"

        if origin not in self._parsers:
            async with self._get_lock(origin):
                if origin not in self._parsers:
                    self._parsers[origin] = await self._load_parser(client, origin)

        parser = self._parsers[origin]
        if parser is None:
            return True
        return parser.can_fetch(self._user_agent, url)
