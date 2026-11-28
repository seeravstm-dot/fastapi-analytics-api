"""What a provider is, and the distinction the failover logic turns on.

A failure is either **transient** - a timeout, a 429, a 502, the provider
having a bad ten minutes - or **permanent**: a rejected key, a model name that
does not exist, a malformed request. Retrying the first is right and retrying
the second burns the time budget to arrive at the same answer, so every
provider error says which it is.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

__all__ = ["Provider", "ProviderError", "Completion"]


class ProviderError(Exception):
    """A provider failed to answer.

    Parameters
    ----------
    transient:
        ``True`` when retrying could plausibly work: timeout, rate limit,
        server error. ``False`` for anything a retry cannot fix - bad
        credentials, unknown model, malformed request.
    """

    def __init__(self, message: str, *, transient: bool = True) -> None:
        super().__init__(message)
        self.transient = transient


@dataclass(frozen=True, slots=True)
class Completion:
    text: str
    provider: str
    #: Set when the provider reports it; used for cost accounting.
    tokens: int | None = None


class Provider(Protocol):
    name: str

    async def complete(self, prompt: str, *, timeout: float) -> Completion: ...
