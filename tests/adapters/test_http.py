import threading
from collections.abc import Callable

import httpx
import pytest

from litpilot.adapters.http import MAX_RETRIES, USER_AGENT, HostThrottles, Throttle, get
from litpilot.domain.sources import SourceError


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


class FrozenClock:
    """Time that does not move while callers sleep: what each one is told to wait shows
    the slot it was given."""

    def __init__(self) -> None:
        self.sleeps: list[float] = []
        self._lock = threading.Lock()

    def now(self) -> float:
        return 100.0

    def sleep(self, seconds: float) -> None:
        with self._lock:
            self.sleeps.append(seconds)


def test_callers_sharing_a_throttle_get_successive_slots() -> None:
    # Workers that ask before the previous one has slept must not all wait the same
    # interval and then fire together.
    clock = FrozenClock()
    throttle = Throttle(3.0, now=clock.now, sleep=clock.sleep)
    for _ in range(4):
        throttle.wait()
    assert clock.sleeps == [3.0, 6.0, 9.0]


def test_threads_sharing_a_throttle_each_get_their_own_slot() -> None:
    clock = FrozenClock()
    throttle = Throttle(1.0, now=clock.now, sleep=clock.sleep)
    threads = [threading.Thread(target=throttle.wait) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(clock.sleeps) == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]


def test_each_host_has_its_own_throttle_and_interval() -> None:
    clock = FrozenClock()
    hosts = HostThrottles({"arxiv.org": 3.0}, 1.0, clock=(clock.now, clock.sleep))
    for url in (
        "https://arxiv.org/pdf/1",
        "https://www.nature.com/a.pdf",
        "https://export.arxiv.org/pdf/2",  # a subdomain shares its domain's limit
        "https://NATURE.com/b.pdf",  # another host than www.nature.com
        "https://www.nature.com/c.pdf",
    ):
        hosts.for_url(url).wait()
    assert clock.sleeps == [3.0, 1.0]


def test_a_host_named_like_a_listed_one_is_not_that_host() -> None:
    clock = FrozenClock()
    hosts = HostThrottles({"arxiv.org": 3.0}, 1.0, clock=(clock.now, clock.sleep))
    assert hosts.for_url("https://notarxiv.org/x").min_interval == 1.0
    assert hosts.for_url("https://arxiv.org.evil.test/x").min_interval == 1.0
    assert hosts.for_url("https://ARXIV.org/x").min_interval == 3.0
    assert hosts.for_url("https://arxiv.org/y") is hosts.for_url("https://export.arxiv.org/z")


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


def test_get_can_be_told_to_retry_fewer_times() -> None:
    client, seen = _sequence(*[httpx.Response(503, text="busy")] * 3)
    clock = FakeClock()
    throttle = Throttle(0.0, now=clock.now, sleep=clock.sleep, retries=1)
    with pytest.raises(SourceError) as exc_info:
        get(client, "https://api.test/x", {}, throttle, "src")
    assert str(exc_info.value) == "src: HTTP 503: busy"
    assert (len(seen), clock.sleeps) == (2, [1.0])


def test_get_without_retries_tries_once() -> None:
    client, seen = _sequence(httpx.Response(503, text="busy"), httpx.Response(200))
    with pytest.raises(SourceError) as exc_info:
        get(client, "https://api.test/x", {}, Throttle(0.0, retries=0), "src")
    assert (str(exc_info.value), len(seen)) == ("src: HTTP 503: busy", 1)


def test_every_host_throttle_has_the_retries_it_was_given() -> None:
    hosts = HostThrottles({"arxiv.org": 3.0}, 1.0, retries=1)
    assert [hosts.for_url(u).retries for u in ("https://arxiv.org/", "https://x.test/")] == [1, 1]
    assert HostThrottles({}, 1.0).for_url("https://x.test/").retries == MAX_RETRIES


# ------------------------- a server's Retry-After holds every caller sharing the throttle


def test_a_deferred_throttle_holds_the_next_caller_until_then() -> None:
    clock = FrozenClock()
    throttle = Throttle(1.0, now=clock.now, sleep=clock.sleep)
    throttle.wait()
    throttle.defer(5.0)
    throttle.wait()
    throttle.wait()
    assert clock.sleeps == [5.0, 6.0]


def test_deferring_never_brings_a_reserved_slot_forward() -> None:
    clock = FrozenClock()
    throttle = Throttle(3.0, now=clock.now, sleep=clock.sleep)
    throttle.wait()
    throttle.wait()  # the slot at +3 s is taken
    throttle.defer(1.0)
    throttle.wait()
    assert clock.sleeps == [3.0, 6.0]


@pytest.mark.parametrize(
    ("first", "held"),
    [
        (httpx.Response(429, headers={"Retry-After": "5"}), 5.0),
        (httpx.Response(503), 1.0),  # the first backoff
    ],
)
def test_a_retry_wait_holds_the_other_callers_of_the_throttle(
    first: httpx.Response, held: float
) -> None:
    # Another worker asking the same host while this one waits to retry must wait too:
    # the server asked for a pause, not for this one request to pause.
    client, _ = _sequence(first, httpx.Response(200, text="ok"))
    clock = FrozenClock()
    throttle = Throttle(0.0, now=clock.now, sleep=clock.sleep)
    get(client, "https://api.test/x", {}, throttle, "src")
    before = len(clock.sleeps)
    throttle.wait()  # the other worker, on a clock frozen at the retry's start
    assert clock.sleeps[before:] == [held]


def test_a_network_error_backoff_holds_the_other_callers_too() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ConnectError("no route", request=request)
        return httpx.Response(200, text="ok")

    clock = FrozenClock()
    throttle = Throttle(0.0, now=clock.now, sleep=clock.sleep)
    get(_client(handler), "https://api.test/x", {}, throttle, "src")
    before = len(clock.sleeps)
    throttle.wait()
    assert clock.sleeps[before:] == [1.0]


def test_deferring_a_throttle_not_used_yet_holds_its_first_caller() -> None:
    clock = FrozenClock()
    throttle = Throttle(1.0, now=clock.now, sleep=clock.sleep)
    throttle.defer(4.0)
    throttle.wait()
    assert clock.sleeps == [4.0]
