"""Security headers and a basic in-process rate limit."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict, deque

from flask import Request, Response

CONTENT_SECURITY_POLICY = "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; font-src 'self'; " "connect-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'"


def apply_security_headers(response: Response, request: Request) -> Response:
    """Add the headers every response carries."""
    headers = response.headers
    headers["Content-Security-Policy"] = CONTENT_SECURITY_POLICY
    headers["X-Content-Type-Options"] = "nosniff"
    headers["X-Frame-Options"] = "DENY"
    headers["Referrer-Policy"] = "no-referrer"
    headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=(), payment=()"
    headers["Cross-Origin-Opener-Policy"] = "same-origin"
    if not request.path.startswith("/static/"):
        headers["Cache-Control"] = "no-store"
    if request.is_secure or request.headers.get("X-Forwarded-Proto", "").lower() == "https":
        headers["Strict-Transport-Security"] = "max-age=31536000"
    return response


class RateLimiter:
    """Sliding-window limit per client. State is per process: with several gunicorn workers the effective limit
    is the limit times the number of workers, which is acceptable for a basic guard and is stated in the README."""

    def __init__(self, limit: int, window_seconds: float, max_clients: int = 10_000) -> None:
        self.limit, self.window, self.max_clients = limit, window_seconds, max_clients
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    def check(self, client: str, now: float | None = None) -> tuple[bool, float]:
        """Record one request; returns ``(allowed, seconds_until_the_next_request_is_allowed)``."""
        moment = time.monotonic() if now is None else now
        with self._lock:
            hits = self._hits.get(client)
            if hits is None:
                hits = self._hits[client] = deque()
                while len(self._hits) > self.max_clients:
                    self._hits.popitem(last=False)
            else:
                self._hits.move_to_end(client)
            while hits and moment - hits[0] >= self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return False, max(self.window - (moment - hits[0]), 0.0)
            hits.append(moment)
            return True, 0.0
