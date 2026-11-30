"""Polite HTTP fetching with timeouts, exponential backoff + jitter, and Retry-After."""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from pathlib import Path

import httpx

log = logging.getLogger(__name__)

USER_AGENT = "findex-crawler/0.6 (+https://github.com/LuckyGodser/findex)"
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


@dataclass(frozen=True, slots=True)
class FetchResult:
    """Outcome of fetching a single URL (after any bounded retries)."""

    url: str
    final_url: str
    status: int
    text: str
    num_bytes: int
    elapsed_ms: float
    attempts: int
    error: str | None = None

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300 and self.error is None


@dataclass(frozen=True, slots=True)
class CrawlLogRecord:
    """Structured per-URL crawl log entry."""

    url: str
    status: int
    num_bytes: int
    elapsed_ms: float
    attempts: int
    error: str | None = None

    def format_line(self) -> str:
        err_part = f" error={self.error}" if self.error else ""
        return (
            f"status={self.status} bytes={self.num_bytes} "
            f"elapsed_ms={self.elapsed_ms:.1f} attempts={self.attempts} "
            f"url={self.url}{err_part}"
        )


def parse_retry_after(header_value: str | None, *, max_delay: float = 30.0) -> float | None:
    """Parse HTTP Retry-After header (seconds or HTTP-date) into non-negative seconds."""
    if not header_value:
        return None
    stripped = header_value.strip()
    try:
        seconds = float(stripped)
        return max(0.0, min(seconds, max_delay))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(stripped)
        delta = dt.timestamp() - time.time()
        return max(0.0, min(delta, max_delay))
    except (TypeError, ValueError, OverflowError):
        return None


def _compute_backoff(
    attempt: int,
    *,
    base_delay: float,
    max_delay: float,
    jitter_fn: Callable[[float, float], float],
) -> float:
    exp_delay = min(max_delay, base_delay * (2**attempt))
    return exp_delay + jitter_fn(0.0, min(1.0, base_delay))


async def fetch(
    client: httpx.AsyncClient,
    url: str,
    *,
    timeout: float = 10.0,
    max_retries: int = 3,
    base_delay: float = 0.5,
    max_delay: float = 10.0,
    jitter_fn: Callable[[float, float], float] = random.uniform,
) -> FetchResult:
    """Fetch `url` with `asyncio.timeout` and bounded retries on 429/5xx/timeouts."""
    t0 = time.perf_counter()
    last_status = 0
    last_error: str | None = None

    for attempt in range(max_retries + 1):
        try:
            async with asyncio.timeout(timeout):
                resp = await client.get(
                    url,
                    headers={"User-Agent": USER_AGENT},
                    follow_redirects=True,
                )
            last_status = resp.status_code
            raw_bytes = resp.content
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            if resp.status_code in RETRYABLE_STATUS_CODES:
                last_error = f"HTTP {resp.status_code}"
                if attempt < max_retries:
                    retry_after = (
                        parse_retry_after(resp.headers.get("Retry-After"), max_delay=max_delay)
                        if resp.status_code == 429
                        else None
                    )
                    delay = (
                        retry_after
                        if retry_after is not None
                        else _compute_backoff(
                            attempt,
                            base_delay=base_delay,
                            max_delay=max_delay,
                            jitter_fn=jitter_fn,
                        )
                    )
                    log.warning(
                        "Retryable HTTP %d for %s (attempt %d/%d); sleeping %.2fs",
                        resp.status_code,
                        url,
                        attempt + 1,
                        max_retries + 1,
                        delay,
                    )
                    await asyncio.sleep(delay)
                    continue

                return FetchResult(
                    url=url,
                    final_url=str(resp.url),
                    status=resp.status_code,
                    text="",
                    num_bytes=len(raw_bytes),
                    elapsed_ms=elapsed_ms,
                    attempts=attempt + 1,
                    error=last_error,
                )

            if 400 <= resp.status_code < 500:
                return FetchResult(
                    url=url,
                    final_url=str(resp.url),
                    status=resp.status_code,
                    text="",
                    num_bytes=len(raw_bytes),
                    elapsed_ms=elapsed_ms,
                    attempts=attempt + 1,
                    error=f"HTTP {resp.status_code}",
                )

            return FetchResult(
                url=url,
                final_url=str(resp.url),
                status=resp.status_code,
                text=resp.text,
                num_bytes=len(raw_bytes),
                elapsed_ms=elapsed_ms,
                attempts=attempt + 1,
                error=None,
            )

        except (TimeoutError, httpx.TimeoutException) as exc:
            last_status = 0
            last_error = f"Timeout ({type(exc).__name__})"
            if attempt < max_retries:
                delay = _compute_backoff(
                    attempt,
                    base_delay=base_delay,
                    max_delay=max_delay,
                    jitter_fn=jitter_fn,
                )
                log.warning(
                    "Timeout fetching %s (attempt %d/%d); sleeping %.2fs",
                    url,
                    attempt + 1,
                    max_retries + 1,
                    delay,
                )
                await asyncio.sleep(delay)
                continue
        except httpx.TooManyRedirects as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            log.warning("Redirect loop for %s: %s", url, exc)
            return FetchResult(
                url=url,
                final_url=url,
                status=0,
                text="",
                num_bytes=0,
                elapsed_ms=elapsed_ms,
                attempts=attempt + 1,
                error="TooManyRedirects",
            )
        except httpx.RequestError as exc:
            last_status = 0
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                delay = _compute_backoff(
                    attempt,
                    base_delay=base_delay,
                    max_delay=max_delay,
                    jitter_fn=jitter_fn,
                )
                log.warning(
                    "Network error fetching %s (%s, attempt %d/%d); sleeping %.2fs",
                    url,
                    type(exc).__name__,
                    attempt + 1,
                    max_retries + 1,
                    delay,
                )
                await asyncio.sleep(delay)
                continue

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return FetchResult(
        url=url,
        final_url=url,
        status=last_status,
        text="",
        num_bytes=0,
        elapsed_ms=elapsed_ms,
        attempts=max_retries + 1,
        error=last_error or "Unknown fetch failure",
    )


def write_crawl_log(log_path: Path, records: list[CrawlLogRecord]) -> None:
    """Persist per-URL status records to disk."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(rec.format_line() + "\n")
