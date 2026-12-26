"""Lightweight in-memory token-bucket rate limiter (zero external dependencies)."""

from __future__ import annotations

import math
import time
from collections import OrderedDict


class TokenBucketLimiter:
    def __init__(
        self,
        *,
        rate_per_minute: float,
        burst: int,
        max_keys: int = 5000,
    ) -> None:
        self.rate_per_sec = float(rate_per_minute) / 60.0
        self.burst = float(burst)
        self.max_keys = max_keys
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()

    def clear(self) -> None:
        self._buckets.clear()

    def allow(self, key: str, *, now: float | None = None) -> tuple[bool, int]:
        """Check and consume 1 token for key.

        Returns (allowed, retry_after_seconds).
        """
        current = time.monotonic() if now is None else now
        entry = self._buckets.get(key)
        if entry is None:
            tokens = self.burst
            last_ts = current
        else:
            tokens, last_ts = entry
            elapsed = max(0.0, current - last_ts)
            tokens = min(self.burst, tokens + elapsed * self.rate_per_sec)
            last_ts = current
            self._buckets.move_to_end(key)

        if tokens >= 1.0:
            self._buckets[key] = (tokens - 1.0, last_ts)
            while len(self._buckets) > self.max_keys:
                self._buckets.popitem(last=False)
            return True, 0

        needed = 1.0 - tokens
        retry_after = max(1, math.ceil(needed / self.rate_per_sec)) if self.rate_per_sec > 0 else 60
        self._buckets[key] = (tokens, last_ts)
        while len(self._buckets) > self.max_keys:
            self._buckets.popitem(last=False)
        return False, retry_after


# Per-user limit for /api/agent/*: 20 messages/minute with burst 5.
agent_user_limiter = TokenBucketLimiter(rate_per_minute=20, burst=5)

# Per-IP limit for POST /api/eval/token: 60/minute with burst 20
# (generous enough that judge eval suites never get blocked).
eval_token_ip_limiter = TokenBucketLimiter(rate_per_minute=60, burst=20)

# Per-user limit for POST /api/voice/transcribe: 20/minute with burst 5.
voice_transcribe_user_limiter = TokenBucketLimiter(rate_per_minute=20, burst=5)
