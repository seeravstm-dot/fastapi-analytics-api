"""Failover: the order of attempts, the retry rules and the circuit breaker.

Nothing here sleeps. The clock and the sleep function are injected, so a
sixty-second cooldown expiring is a variable assignment.
"""

from __future__ import annotations

import asyncio

import pytest

from app.providers.base import Completion, ProviderError
from app.providers.fallback import (
    AllProvidersFailed,
    CircuitBreaker,
    ProviderChain,
)


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class Recorder:
    """Records requested sleeps without serving them."""

    def __init__(self) -> None:
        self.waits: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.waits.append(seconds)


class Fake:
    """A provider that behaves as scripted."""

    def __init__(
        self,
        name: str,
        *,
        answer: str | None = None,
        fail_times: int = 0,
        error: str = "boom",
        transient: bool = True,
        hang: bool = False,
        raises: Exception | None = None,
    ) -> None:
        self.name = name
        self.answer = answer
        self.fail_times = fail_times
        self.error = error
        self.transient = transient
        self.hang = hang
        self.raises = raises
        self.calls = 0

    async def complete(self, prompt: str, *, timeout: float) -> Completion:
        self.calls += 1

        if self.hang:
            # Ignores its own timeout, the way a stuck connection does.
            await asyncio.sleep(3600)

        if self.raises is not None:
            raise self.raises

        if self.fail_times > 0:
            self.fail_times -= 1
            raise ProviderError(self.error, transient=self.transient)

        if self.answer is None:
            raise ProviderError(self.error, transient=self.transient)
        return Completion(text=self.answer, provider=self.name)


def chain(*providers, **kwargs) -> ProviderChain:
    kwargs.setdefault("sleep", Recorder())
    return ProviderChain(list(providers), **kwargs)


# ------------------------------------------------------------------- ordering


async def test_the_first_provider_answers() -> None:
    first = Fake("first", answer="SELECT 1")
    second = Fake("second", answer="SELECT 2")

    result = await chain(first, second).complete("q")

    assert result.text == "SELECT 1"
    assert result.provider == "first"
    assert second.calls == 0
    assert result.fell_back is False


async def test_the_second_answers_when_the_first_is_down() -> None:
    first = Fake("first", error="HTTP 503")
    second = Fake("second", answer="SELECT 2")

    result = await chain(first, second, attempts_per_provider=1).complete("q")

    assert result.provider == "second"
    assert result.fell_back is True
    assert result.attempts[0].provider == "first"
    assert "503" in result.attempts[0].error


async def test_it_walks_the_whole_chain() -> None:
    providers = [Fake(f"p{i}", error="down") for i in range(3)]
    last = Fake("last", answer="SELECT 1")

    result = await chain(*providers, last, attempts_per_provider=1).complete("q")

    assert result.provider == "last"
    assert len(result.attempts) == 3


async def test_all_failing_raises_with_every_reason() -> None:
    first = Fake("first", error="HTTP 500")
    second = Fake("second", error="bad key", transient=False)

    with pytest.raises(AllProvidersFailed) as excinfo:
        await chain(first, second, attempts_per_provider=1).complete("q")

    message = str(excinfo.value)
    assert "first: HTTP 500" in message
    assert "second: bad key" in message


def test_an_empty_chain_is_a_configuration_error() -> None:
    with pytest.raises(ValueError, match="at least one provider"):
        ProviderChain([])


# -------------------------------------------------------------------- retries


async def test_a_transient_failure_is_retried_on_the_same_provider() -> None:
    flaky = Fake("flaky", answer="SELECT 1", fail_times=1)

    result = await chain(flaky, attempts_per_provider=2).complete("q")

    assert result.provider == "flaky"
    assert flaky.calls == 2


async def test_a_permanent_failure_is_not_retried() -> None:
    """Retrying a rejected API key spends the time budget to learn nothing."""
    broken = Fake("broken", error="401 unauthorized", transient=False)
    backup = Fake("backup", answer="SELECT 1")

    result = await chain(broken, backup, attempts_per_provider=5).complete("q")

    assert broken.calls == 1
    assert result.provider == "backup"


async def test_retries_back_off() -> None:
    recorder = Recorder()
    flaky = Fake("flaky", error="HTTP 500")

    with pytest.raises(AllProvidersFailed):
        await chain(flaky, attempts_per_provider=3, sleep=recorder).complete("q")

    assert recorder.waits == [1.0, 2.0]  # no sleep after the final attempt


async def test_a_hanging_provider_is_cut_off() -> None:
    """The outer wait_for is the guarantee: without it one stuck connection
    holds the request open past any limit the caller set."""
    stuck = Fake("stuck", hang=True)
    backup = Fake("backup", answer="SELECT 1")

    result = await chain(
        stuck, backup, timeout=0.01, attempts_per_provider=1
    ).complete("q")

    assert result.provider == "backup"
    assert result.attempts[0].error == "timeout"


async def test_a_provider_bug_does_not_take_the_request_down() -> None:
    """A TypeError in a provider is a bug, not an outage. The request should
    still be answered by the next one."""
    buggy = Fake("buggy", raises=TypeError("bad adapter"))
    backup = Fake("backup", answer="SELECT 1")

    result = await chain(buggy, backup).complete("q")

    assert result.provider == "backup"
    assert "TypeError" in result.attempts[0].error
    assert buggy.calls == 1  # treated as permanent


# ------------------------------------------------------------ circuit breaker


def test_the_breaker_opens_after_the_threshold() -> None:
    breaker = CircuitBreaker(threshold=3, cooldown=60, clock=Clock())

    for _ in range(2):
        breaker.record_failure("p")
    assert breaker.is_open("p") is False

    breaker.record_failure("p")
    assert breaker.is_open("p") is True


def test_a_success_resets_the_count() -> None:
    breaker = CircuitBreaker(threshold=3, cooldown=60, clock=Clock())

    breaker.record_failure("p")
    breaker.record_failure("p")
    breaker.record_success("p")
    breaker.record_failure("p")

    assert breaker.is_open("p") is False
    assert breaker.failures("p") == 1


def test_the_breaker_closes_after_the_cooldown() -> None:
    clock = Clock()
    breaker = CircuitBreaker(threshold=2, cooldown=60, clock=clock)

    breaker.record_failure("p")
    breaker.record_failure("p")
    assert breaker.is_open("p") is True

    clock.advance(59)
    assert breaker.is_open("p") is True

    clock.advance(2)
    assert breaker.is_open("p") is False


def test_one_failure_after_the_cooldown_reopens_it_at_once() -> None:
    """A half-open probe that fails must not need the full threshold again."""
    clock = Clock()
    breaker = CircuitBreaker(threshold=2, cooldown=60, clock=clock)

    breaker.record_failure("p")
    breaker.record_failure("p")
    clock.advance(61)
    assert breaker.is_open("p") is False

    breaker.record_failure("p")
    assert breaker.is_open("p") is True


def test_breakers_are_per_provider() -> None:
    breaker = CircuitBreaker(threshold=1, cooldown=60, clock=Clock())

    breaker.record_failure("a")

    assert breaker.is_open("a") is True
    assert breaker.is_open("b") is False


async def test_an_open_breaker_skips_the_provider_without_calling_it() -> None:
    dead = Fake("dead", error="down")
    good = Fake("good", answer="SELECT 1")
    breaker = CircuitBreaker(threshold=1, cooldown=60, clock=Clock())
    chained = chain(dead, good, attempts_per_provider=1, breaker=breaker)

    await chained.complete("q")  # dead fails once, which opens its breaker
    calls_after_first = dead.calls

    await chained.complete("q")
    await chained.complete("q")

    assert dead.calls == calls_after_first  # never called again while open


async def test_a_skipped_provider_is_reported_as_skipped() -> None:
    dead = Fake("dead", error="down")
    good = Fake("good", answer="SELECT 1")
    breaker = CircuitBreaker(threshold=1, cooldown=60, clock=Clock())
    chained = chain(dead, good, attempts_per_provider=1, breaker=breaker)

    await chained.complete("q")
    result = await chained.complete("q")

    assert result.attempts[0].skipped is True
    assert result.attempts[0].error == "circuit open"


async def test_all_breakers_open_still_tries_everything() -> None:
    """A breaker whose worst case is "the service answers nothing" is worse
    than the failure it was added to contain."""
    recovered = Fake("recovered", answer="SELECT 1")
    breaker = CircuitBreaker(threshold=1, cooldown=600, clock=Clock())
    breaker.record_failure("recovered")
    assert breaker.is_open("recovered") is True

    result = await chain(recovered, attempts_per_provider=1, breaker=breaker).complete("q")

    assert result.provider == "recovered"


async def test_the_breaker_reopens_the_chain_after_a_cooldown() -> None:
    clock = Clock()
    primary = Fake("primary", error="down")
    backup = Fake("backup", answer="from backup")
    breaker = CircuitBreaker(threshold=1, cooldown=60, clock=clock)
    chained = chain(primary, backup, attempts_per_provider=1, breaker=breaker)

    await chained.complete("q")
    calls_while_open = primary.calls

    clock.advance(61)
    primary.answer = "from primary"  # it came back
    result = await chained.complete("q")

    assert primary.calls == calls_while_open + 1
    assert result.provider == "primary"
