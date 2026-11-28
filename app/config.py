"""Build the provider chain from the environment.

The chain's order is configuration, not code: which endpoint is tried first
depends on price and latency on the day, and that should not need a deploy.
``PROVIDERS=groq,openrouter,template`` is the whole knob.

:class:`TemplateProvider` is appended automatically unless it is already in
the list, so the service degrades to keyword-matched SQL instead of returning
503 when every endpoint is down. Dropping it is possible - leave it out and
set ``ALLOW_NO_TEMPLATE=1`` - but it has to be deliberate.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from .providers.base import Provider
from .providers.fallback import CircuitBreaker, ProviderChain
from .providers.openai_compatible import OpenAICompatibleProvider
from .providers.template import TemplateProvider

__all__ = ["Settings", "ConfigError", "build_chain", "KNOWN_ENDPOINTS"]


class ConfigError(RuntimeError):
    pass


#: ``name -> (base_url, env var holding the key, default model)``. Adding an
#: endpoint is one line here; nothing else changes.
KNOWN_ENDPOINTS: dict[str, tuple[str, str, str]] = {
    "openrouter": (
        "https://openrouter.ai/api/v1",
        "OPENROUTER_API_KEY",
        "meta-llama/llama-3.3-70b-instruct",
    ),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "llama-3.3-70b-versatile"),
    "ollama": ("http://localhost:11434/v1", "OLLAMA_API_KEY", "llama3.1"),
}


@dataclass(frozen=True, slots=True)
class Settings:
    database_path: str = "data/analytics.db"
    provider_names: tuple[str, ...] = ("template",)
    models: dict[str, str] = field(default_factory=dict)
    api_keys: dict[str, str] = field(default_factory=dict)
    request_timeout: float = 20.0
    attempts_per_provider: int = 2
    breaker_threshold: int = 3
    breaker_cooldown: float = 60.0
    max_limit: int = 1_000
    log_level: str = "INFO"

    @classmethod
    def load(cls, env: dict[str, str] | None = None) -> Settings:
        env = dict(os.environ if env is None else env)

        names = tuple(
            part.strip().lower()
            for part in env.get("PROVIDERS", "template").split(",")
            if part.strip()
        ) or ("template",)

        for name in names:
            if name != "template" and name not in KNOWN_ENDPOINTS:
                raise ConfigError(
                    f"unknown provider {name!r}; known: "
                    f"{', '.join(['template', *KNOWN_ENDPOINTS])}"
                )

        if "template" not in names and env.get("ALLOW_NO_TEMPLATE", "") != "1":
            names = (*names, "template")

        api_keys = {}
        models = {}
        for name in names:
            if name == "template":
                continue
            _, key_var, default_model = KNOWN_ENDPOINTS[name]
            key = env.get(key_var, "").strip()
            if not key:
                raise ConfigError(
                    f"{key_var} is required because {name} is in PROVIDERS"
                )
            api_keys[name] = key
            models[name] = env.get(f"{name.upper()}_MODEL", default_model).strip()

        return cls(
            database_path=env.get("DATABASE_PATH", "data/analytics.db"),
            provider_names=names,
            models=models,
            api_keys=api_keys,
            request_timeout=float(env.get("REQUEST_TIMEOUT", "20")),
            attempts_per_provider=int(env.get("ATTEMPTS_PER_PROVIDER", "2")),
            breaker_threshold=int(env.get("BREAKER_THRESHOLD", "3")),
            breaker_cooldown=float(env.get("BREAKER_COOLDOWN", "60")),
            max_limit=int(env.get("MAX_LIMIT", "1000")),
            log_level=env.get("LOG_LEVEL", "INFO").upper(),
        )


def build_chain(settings: Settings) -> ProviderChain:
    providers: list[Provider] = []

    for name in settings.provider_names:
        if name == "template":
            providers.append(TemplateProvider())
            continue
        base_url, _, _ = KNOWN_ENDPOINTS[name]
        providers.append(
            OpenAICompatibleProvider(
                name=name,
                base_url=base_url,
                api_key=settings.api_keys[name],
                model=settings.models[name],
            )
        )

    return ProviderChain(
        providers,
        timeout=settings.request_timeout,
        attempts_per_provider=settings.attempts_per_provider,
        breaker=CircuitBreaker(
            threshold=settings.breaker_threshold, cooldown=settings.breaker_cooldown
        ),
    )
