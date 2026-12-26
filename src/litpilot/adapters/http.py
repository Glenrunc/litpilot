"""Shared HTTP helpers: per-source and per-host throttling, retries on transient errors."""

import threading
import time
from collections.abc import Callable, Mapping
from urllib.parse import urlsplit

import httpx

from litpilot.domain.sources import SourceError

USER_AGENT = "litpilot (literature review tool)"
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
MAX_RETRIES = 3
# A longer Retry-After (OpenAlex sends hours when a daily budget is spent) is reported
# as an error at once instead of leaving the search waiting.
MAX_RETRY_AFTER = 60.0


class Throttle:
    """How requests to one source are paced: at least `min_interval` seconds apart, and
    `retries` more attempts for a transient failure (see get).

    Several threads may share it: each caller is given the next free slot, then sleeps
    until it outside the lock, so callers never fire together."""

    def __init__(
        self,
        min_interval: float,
        now: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        retries: int = MAX_RETRIES,
    ) -> None:
        self.min_interval = min_interval
        self.now = now
        self.sleep = sleep
        self.retries = retries
        self._last: float | None = None
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = self.now()
            slot = now if self._last is None else max(now, self._last + self.min_interval)
            self._last = slot
        if slot > now:
            self.sleep(slot - now)

    def defer(self, seconds: float) -> None:
        """Hold every caller's next request until `seconds` from now (a server's
        Retry-After, or a backoff after an error); a slot already given is kept."""
        with self._lock:
            held = self.now() + seconds - self.min_interval
            self._last = held if self._last is None else max(self._last, held)


class HostThrottles:
    """One Throttle per host, created on first use and shared by every caller: a listed
    domain's interval covers it and its subdomains, any other host gets `default`. All
    of them allow `retries` more attempts."""

    def __init__(
        self,
        intervals: Mapping[str, float],
        default: float,
        retries: int = MAX_RETRIES,
        clock: tuple[Callable[[], float], Callable[[float], None]] = (time.monotonic, time.sleep),
    ) -> None:
        self.intervals = dict(intervals)
        self.default = default
        self.retries = retries
        self.now, self.sleep = clock
        self._throttles: dict[str, Throttle] = {}
        self._lock = threading.Lock()

    def for_url(self, url: str) -> Throttle:
        host = (urlsplit(url).hostname or "").lower()
        name = next((d for d in self.intervals if host == d or host.endswith(f".{d}")), host)
        with self._lock:
            throttle = self._throttles.get(name)
            if throttle is None:
                interval = self.intervals.get(name, self.default)
                throttle = Throttle(interval, self.now, self.sleep, self.retries)
                self._throttles[name] = throttle
        return throttle


def _retry_delay(response: httpx.Response | None, attempt: int) -> float:
    header = response.headers.get("Retry-After", "") if response is not None else ""
    return float(header) if header.isdigit() else float(2**attempt)


def _pause(throttle: Throttle, delay: float) -> None:
    """Wait before a retry, holding the throttle's other callers (other workers asking
    the same host) for as long: the server asked for a pause, not one request."""
    throttle.defer(delay)
    throttle.sleep(delay)


def get(
    client: httpx.Client,
    url: str,
    params: Mapping[str, str],
    throttle: Throttle,
    source: str,
) -> httpx.Response:
    """GET with throttling; retry 429/5xx and network errors up to throttle.retries
    times (MAX_RETRIES unless the source says otherwise).

    Raise SourceError when the last attempt still fails, or at once when the server asks
    to wait longer than MAX_RETRY_AFTER.
    """

    def send() -> httpx.Response:
        throttle.wait()
        try:
            return client.get(url, params=params, headers={"User-Agent": USER_AGENT})
        except httpx.TransportError as exc:  # timeouts, refused or dropped connections
            raise SourceError(f"{source}: network error: {exc}") from exc

    for attempt in range(throttle.retries):
        try:
            response = send()
        except SourceError:
            _pause(throttle, _retry_delay(None, attempt))
            continue
        if response.status_code not in RETRY_STATUSES:
            break
        delay = _retry_delay(response, attempt)
        if delay > MAX_RETRY_AFTER:
            break
        _pause(throttle, delay)
    else:
        response = send()
    if response.is_error:
        raise SourceError(f"{source}: HTTP {response.status_code}: {response.text[:300]}")
    return response
