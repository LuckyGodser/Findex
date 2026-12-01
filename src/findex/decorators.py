"""Reusable decorators for timing and diagnostics."""

from __future__ import annotations

import functools
import logging
import time
from collections.abc import Callable
from typing import ParamSpec, TypeVar

log = logging.getLogger(__name__)

P = ParamSpec("P")
R = TypeVar("R")


def timed[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """Log wall-clock execution time of a function at DEBUG level."""

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        t0 = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            log.debug("%s completed in %.2f ms", fn.__qualname__, elapsed_ms)

    return wrapper
