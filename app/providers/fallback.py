"""Try providers in order until one answers.

The point is not the loop - that is ten lines - but the three decisions
around it.

**Transient versus permanent.** A timeout is worth retrying; a rejected API
key is not. Retrying a permanent failure spends the request's time budget to
reach the answer it already had.

**A circuit breaker, so a dead provider stops costing time.** After a few
consecutive failures a provider is skipped for a cooldown. Without it every
request pays the full timeout for a provider that has been down for an hour,
and the whole service gets slower rather than failing over.

**A breaker that cannot deadlock the service.** If every provider's breaker is
open, they are all tried anyway. A breaker whose worst case is "the service
answers nothing at all" is worse than the failure it was added to contain -
and the state it is reacting to is a few minutes old, while the request is now.

Time and sleeping are injected, so the tests cover cooldown expiry and retry
backoff without any test sleeping.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

from .base import Completion, Provider, ProviderError

__all__ = ["ProviderChain", "ChainResult", "Attempt", "AllProvidersFailed", "CircuitBreaker"]

log = logging.getLogger("providers.fallback")


class AllProvidersFailed(RuntimeError):
    """Every provider in the chain failed. Carries what each one said."""

    def __init__(self, attempts: Sequence["Attempt"]) -> None:
        self.attempts = list(attempts)
        detail = "; ".join(f"{a.provider}: {a.error}" for a in self.attempts) or "no providers"
        super().__init__(f"all providers failed ({detail})")


@dataclass(frozen=True, slots=True)
class Attempt:
    provider: str
    error: str
    transient: bool
    skipped: bool = False


@dataclass(frozen=True, slots=True)
class ChainResult:
    completion: Completion
    #: Everything that failed before the one that worked. Logged per request,
    #: because "which provider actually answered" is the first question when
    #: latency or quality changes.
    attempts: tuple[Attempt, ...] = ()

    @property
    def provider(self) -> str:
        return self.completion.provider

    @property
    def text(self) -> str:
        return self.completion.text

    @property
    def fell_back(self) -> bool:
        return bool(self.attempts)


@dataclass
class CircuitBreaker:
    """Counts consecutive failures per provider and opens for a cooldown."""

    threshold: int = 3
    cooldown: float = 60.0
    clock: Callable[[], float] = time.monotonic
    _failures: dict[str, int] = field(default_factory=dict)
    _opened_at: dict[str, float] = field(default_factory=dict)

    def is_open(self, provider: str) -> bool:
        opened = self._opened_at.get(provider)
        if opened is None:
            return False
        if self.clock() - opened >= self.cooldown:
            # Cooldown elapsed: let one request through to find out whether the
            # provider is back. Failing again re-opens it immediately.
            del self._opened_at[provider]
            self._failures[provider] = self.threshold - 1
            return False
        return True

    def record_success(self, provider: str) -> None:
        self._failures.pop(provider, None)
        self._opened_at.pop(provider, None)

    def record_failure(self, provider: str) -> None:
        count = self._failures.get(provider, 0) + 1
        self._failures[provider] = count
        if count >= self.threshold:
            self._opened_at[provider] = self.clock()
            log.warning("circuit opened for %s after %d failures", provider, count)

    def failures(self, provider: str) -> int:
        return self._failures.get(provider, 0)


class ProviderChain:
    def __init__(
        self,
        providers: Sequence[Provider],
        *,
        timeout: float = 20.0,
        attempts_per_provider: int = 2,
        breaker: CircuitBreaker | None = None,
        sleep: Callable[[float], object] = asyncio.sleep,
    ) -> None:
        if not providers:
            raise ValueError("a chain needs at least one provider")
        self.providers = list(providers)
        self.timeout = timeout
        self.attempts_per_provider = attempts_per_provider
        self.breaker = breaker or CircuitBreaker()
        self._sleep = sleep

    async def complete(self, prompt: str) -> ChainResult:
        attempts: list[Attempt] = []

        available = [p for p in self.providers if not self.breaker.is_open(p.name)]
        if not available:
            # Every breaker is open. Answering nothing is worse than paying a
            # timeout, and the breaker state is minutes old while this request
            # is now.
            log.warning("every provider's circuit is open; trying all of them anyway")
            available = list(self.providers)

        for provider in self.providers:
            if provider not in available:
                attempts.append(
                    Attempt(provider.name, "circuit open", transient=True, skipped=True)
                )
                continue

            outcome = await self._try_provider(provider, prompt, attempts)
            if outcome is not None:
                if attempts:
                    log.info(
                        "answered by %s after %d failed provider(s)",
                        provider.name,
                        len([a for a in attempts if not a.skipped]),
                    )
                return ChainResult(outcome, tuple(attempts))

        raise AllProvidersFailed(attempts)

    async def _try_provider(
        self, provider: Provider, prompt: str, attempts: list[Attempt]
    ) -> Completion | None:
        for attempt in range(1, self.attempts_per_provider + 1):
            try:
                completion = await asyncio.wait_for(
                    provider.complete(prompt, timeout=self.timeout),
                    timeout=self.timeout,
                )
            except asyncio.TimeoutError:
                # The provider ignored its own timeout. wait_for is the outer
                # guarantee: without it one hung connection holds the request
                # open past any limit the caller set.
                self.breaker.record_failure(provider.name)
                attempts.append(Attempt(provider.name, "timeout", transient=True))
            except ProviderError as exc:
                self.breaker.record_failure(provider.name)
                attempts.append(Attempt(provider.name, str(exc), transient=exc.transient))
                if not exc.transient:
                    return None  # a retry cannot fix this; move on at once
            except Exception as exc:  # a provider bug, not a provider outage
                self.breaker.record_failure(provider.name)
                attempts.append(
                    Attempt(provider.name, f"{type(exc).__name__}: {exc}", transient=False)
                )
                return None
            else:
                self.breaker.record_success(provider.name)
                return completion

            if attempt < self.attempts_per_provider:
                await self._sleep(2.0 ** (attempt - 1))

        return None
