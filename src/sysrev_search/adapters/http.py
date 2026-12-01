"""Shared HTTP helpers: per-source throttling and retries on transient errors."""

import time
from collections.abc import Callable, Mapping

import httpx

from sysrev_search.domain.sources import SourceError

USER_AGENT = "sysrev-search (systematic review search tool)"
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
MAX_RETRIES = 3
# A longer Retry-After (OpenAlex sends hours when a daily budget is spent) is reported
# as an error at once instead of leaving the search waiting.
MAX_RETRY_AFTER = 60.0


class Throttle:
    """Keep at least `min_interval` seconds between requests to one source."""

    def __init__(
        self,
        min_interval: float,
        now: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.min_interval = min_interval
        self.now = now
        self.sleep = sleep
        self._last: float | None = None

    def wait(self) -> None:
        if self._last is not None:
            remaining = self.min_interval - (self.now() - self._last)
            if remaining > 0:
                self.sleep(remaining)
        self._last = self.now()


def _retry_delay(response: httpx.Response | None, attempt: int) -> float:
    header = response.headers.get("Retry-After", "") if response is not None else ""
    return float(header) if header.isdigit() else float(2**attempt)


def get(
    client: httpx.Client,
    url: str,
    params: Mapping[str, str],
    throttle: Throttle,
    source: str,
) -> httpx.Response:
    """GET with throttling; retry 429/5xx and network errors up to MAX_RETRIES times.

    Raise SourceError when the last attempt still fails, or at once when the server asks
    to wait longer than MAX_RETRY_AFTER.
    """

    def send() -> httpx.Response:
        throttle.wait()
        try:
            return client.get(url, params=params, headers={"User-Agent": USER_AGENT})
        except httpx.TransportError as exc:  # timeouts, refused or dropped connections
            raise SourceError(f"{source}: network error: {exc}") from exc

    for attempt in range(MAX_RETRIES):
        try:
            response = send()
        except SourceError:
            throttle.sleep(_retry_delay(None, attempt))
            continue
        if response.status_code not in RETRY_STATUSES:
            break
        delay = _retry_delay(response, attempt)
        if delay > MAX_RETRY_AFTER:
            break
        throttle.sleep(delay)
    else:
        response = send()
    if response.is_error:
        raise SourceError(f"{source}: HTTP {response.status_code}: {response.text[:300]}")
    return response
