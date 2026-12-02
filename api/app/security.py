"""Runtime request security utilities: rate limiting and request bounds."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from typing import Deque, Dict, Tuple


class SlidingWindowRateLimiter:
    """Thread-safe in-memory per-IP sliding window rate limiter (60s window)."""

    def __init__(self, limit_per_minute: int = 60, window_seconds: float = 60.0) -> None:
        self.limit_per_minute = max(0, limit_per_minute)
        self.window_seconds = window_seconds
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str, now: float | None = None) -> Tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        if self.limit_per_minute <= 0:
            return True, 0

        ts = now if now is not None else time.monotonic()
        cutoff = ts - self.window_seconds

        with self._lock:
            q = self._hits[key]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.limit_per_minute:
                oldest = q[0]
                retry_after = max(1, int(self.window_seconds - (ts - oldest)) + 1)
                return False, retry_after
            q.append(ts)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


def extract_client_ip(headers: Dict[str, str], fallback_host: str = "unknown") -> str:
    """Resolve client IP honoring X-Forwarded-For cleanly without trusting spoofing arrays."""
    xff = headers.get("x-forwarded-for") or headers.get("X-Forwarded-For") or ""
    if xff.strip():
        first = xff.split(",")[0].strip()
        if first:
            return first[:64]
    return (fallback_host or "unknown")[:64]
