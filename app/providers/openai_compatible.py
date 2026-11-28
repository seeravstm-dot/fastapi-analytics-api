"""A provider for any OpenAI-compatible ``/chat/completions`` endpoint.

One class covers most hosted endpoints and a local Ollama, because they all
speak the same request shape. The differences that matter are the base URL,
the model name and the header the key goes in - so those are arguments, not
subclasses.

What the class contributes beyond ``httpx.post`` is the status-code mapping:
turning 401 and 429 into the right kind of :class:`ProviderError` is what lets
:mod:`app.providers.fallback` decide whether retrying is worth anything.
"""

from __future__ import annotations

import logging

from .base import Completion, ProviderError

__all__ = ["OpenAICompatibleProvider"]

log = logging.getLogger("providers.openai_compatible")

#: Statuses worth another attempt. Everything else is a request that will be
#: rejected the same way next time.
TRANSIENT_STATUSES = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})


class OpenAICompatibleProvider:
    def __init__(
        self,
        *,
        name: str,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 600,
        client: object | None = None,
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        # Zero temperature: the same question should produce the same SQL.
        # A query that changes shape between two identical requests is
        # impossible to cache and unpleasant to debug.
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = client

    def _http(self):
        if self._client is None:
            import httpx

            self._client = httpx.AsyncClient(base_url=self.base_url)
        return self._client

    async def complete(self, prompt: str, *, timeout: float = 20.0) -> Completion:
        try:
            response = await self._http().post(
                "/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens,
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=timeout,
            )
        except Exception as exc:
            # Connection refused, DNS failure, read timeout: all worth one
            # more attempt, none worth a traceback in the response.
            raise ProviderError(f"{type(exc).__name__}: {exc}", transient=True) from exc

        if response.status_code in TRANSIENT_STATUSES:
            raise ProviderError(
                f"HTTP {response.status_code}", transient=True
            )
        if response.status_code >= 400:
            # 401, 403, 404 on the model name, 400 on a malformed request.
            # Retrying reaches the same answer more slowly.
            raise ProviderError(
                f"HTTP {response.status_code}: {response.text[:200]}", transient=False
            )

        try:
            body = response.json()
            text = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            # A 200 with a body in an unexpected shape. Transient, because a
            # truncated or empty response often is.
            raise ProviderError(f"unreadable response: {exc}", transient=True) from exc

        if not (text or "").strip():
            raise ProviderError("empty completion", transient=True)

        usage = body.get("usage") or {}
        return Completion(
            text=text,
            provider=self.name,
            tokens=usage.get("total_tokens"),
        )

    async def aclose(self) -> None:
        if self._client is not None and hasattr(self._client, "aclose"):
            await self._client.aclose()
