from collections.abc import Callable

import httpx
import pytest

from sysrev_search.adapters.http import MAX_RETRIES, USER_AGENT, Throttle, get
from sysrev_search.domain.sources import SourceError


class FakeClock:
    def __init__(self) -> None:
        self.t = 100.0
        self.sleeps: list[float] = []

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += seconds


def _throttle(interval: float = 0.0) -> tuple[Throttle, FakeClock]:
    clock = FakeClock()
    return Throttle(interval, now=clock.now, sleep=clock.sleep), clock


def _client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _sequence(*responses: httpx.Response) -> tuple[httpx.Client, list[httpx.Request]]:
    seen: list[httpx.Request] = []
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return queue.pop(0)

    return _client(handler), seen


# ----------------------------------------------------------------------- throttle


def test_throttle_first_call_does_not_sleep() -> None:
    throttle, clock = _throttle(0.5)
    throttle.wait()
    assert clock.sleeps == []


def test_throttle_sleeps_the_remaining_interval() -> None:
    throttle, clock = _throttle(0.5)
    throttle.wait()
    clock.t += 0.2
    throttle.wait()
    assert clock.sleeps == [pytest.approx(0.3)]


def test_throttle_does_not_sleep_after_interval_elapsed() -> None:
    throttle, clock = _throttle(0.5)
    throttle.wait()
    clock.t += 0.5
    throttle.wait()
    assert clock.sleeps == []


# ---------------------------------------------------------------------------- get


def test_get_sends_params_and_user_agent() -> None:
    client, seen = _sequence(httpx.Response(200, text="ok"))
    response = get(client, "https://api.test/x", {"q": "a b"}, _throttle()[0], "src")
    assert response.text == "ok"
    assert (str(seen[0].url), seen[0].headers["User-Agent"]) == (
        "https://api.test/x?q=a+b",
        USER_AGENT,
    )


def test_get_retries_with_retry_after_then_backoff() -> None:
    client, seen = _sequence(
        httpx.Response(429, headers={"Retry-After": "7"}),
        httpx.Response(503),
        httpx.Response(200, text="ok"),
    )
    throttle, clock = _throttle()
    assert get(client, "https://api.test/x", {}, throttle, "src").text == "ok"
    assert (len(seen), clock.sleeps) == (3, [7.0, 2.0])


def test_get_fails_at_once_when_told_to_retry_after_more_than_a_minute() -> None:
    # OpenAlex answers an exhausted daily budget with Retry-After of several hours;
    # sleeping that long would leave the search "running" until the next day.
    body = '{"error": "Rate limit exceeded", "message": "Resets at midnight UTC."}'
    client, seen = _sequence(httpx.Response(429, headers={"Retry-After": "30832"}, text=body))
    throttle, clock = _throttle()
    with pytest.raises(SourceError) as exc_info:
        get(client, "https://api.test/x", {}, throttle, "src")
    assert str(exc_info.value) == f"src: HTTP 429: {body}"
    assert (len(seen), clock.sleeps) == (1, [])


def test_get_still_waits_a_retry_after_of_exactly_a_minute() -> None:
    client, _ = _sequence(
        httpx.Response(429, headers={"Retry-After": "60"}), httpx.Response(200, text="ok")
    )
    throttle, clock = _throttle()
    assert get(client, "https://api.test/x", {}, throttle, "src").text == "ok"
    assert clock.sleeps == [60.0]


def test_get_gives_up_after_max_retries() -> None:
    client, seen = _sequence(*[httpx.Response(500, text="boom")] * (MAX_RETRIES + 1))
    throttle, clock = _throttle()
    with pytest.raises(SourceError) as exc_info:
        get(client, "https://api.test/x", {}, throttle, "src")
    assert str(exc_info.value) == "src: HTTP 500: boom"
    assert (len(seen), clock.sleeps) == (MAX_RETRIES + 1, [1.0, 2.0, 4.0])


def test_get_does_not_retry_client_errors() -> None:
    client, seen = _sequence(httpx.Response(400, text="Invalid query"))
    with pytest.raises(SourceError) as exc_info:
        get(client, "https://api.test/x", {}, _throttle()[0], "openalex")
    assert (str(exc_info.value), len(seen)) == ("openalex: HTTP 400: Invalid query", 1)


def test_get_truncates_long_error_bodies() -> None:
    client, _ = _sequence(httpx.Response(404, text="x" * 1000))
    with pytest.raises(SourceError) as exc_info:
        get(client, "https://api.test/x", {}, _throttle()[0], "s")
    assert str(exc_info.value) == "s: HTTP 404: " + "x" * 300


def test_get_wraps_network_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route", request=request)

    with pytest.raises(SourceError) as exc_info:
        get(_client(handler), "https://api.test/x", {}, _throttle()[0], "pubmed")
    assert str(exc_info.value) == "pubmed: network error: no route"


def test_get_throttles_every_attempt() -> None:
    client, _ = _sequence(httpx.Response(429, headers={"Retry-After": "0"}), httpx.Response(200))
    throttle, clock = _throttle(0.5)
    get(client, "https://api.test/x", {}, throttle, "src")
    # Retry-After 0, then the throttle waits the full 0.5 s before the second attempt.
    assert clock.sleeps == [0.0, 0.5]


# ------------------------------------------ bug: transient network errors were fatal


def test_get_retries_after_a_timeout() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ReadTimeout("The read operation timed out", request=request)
        return httpx.Response(200, text="ok")

    throttle, clock = _throttle()
    response = get(_client(handler), "https://api.test/x", {}, throttle, "europepmc")
    assert (response.text, len(calls), clock.sleeps) == ("ok", 2, [1.0])


def test_get_gives_up_after_repeated_network_errors() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        raise httpx.ConnectError("no route", request=request)

    throttle, clock = _throttle()
    with pytest.raises(SourceError) as exc_info:
        get(_client(handler), "https://api.test/x", {}, throttle, "pubmed")
    assert str(exc_info.value) == "pubmed: network error: no route"
    assert (len(calls), clock.sleeps) == (MAX_RETRIES + 1, [1.0, 2.0, 4.0])
