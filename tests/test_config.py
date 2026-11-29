"""Configuration, which fails at startup or not at all.

A service that starts with a provider in the chain and no key for it works
until the first request, and then fails in a way that looks like an outage.
These tests pin the opposite behaviour.
"""

from __future__ import annotations

import pytest

from app.config import ConfigError, Settings, build_chain


def test_the_default_is_the_template_provider_alone() -> None:
    settings = Settings.load({})

    assert settings.provider_names == ("template",)


def test_the_chain_order_comes_from_configuration() -> None:
    """Which endpoint is tried first depends on price and latency on the day,
    and that should not need a deploy."""
    settings = Settings.load(
        {"PROVIDERS": "groq,openrouter", "GROQ_API_KEY": "k", "OPENROUTER_API_KEY": "k2"}
    )

    assert settings.provider_names[:2] == ("groq", "openrouter")


def test_the_template_provider_is_appended_automatically() -> None:
    """So the service degrades to keyword-matched SQL instead of 503."""
    settings = Settings.load({"PROVIDERS": "groq", "GROQ_API_KEY": "k"})

    assert settings.provider_names[-1] == "template"


def test_dropping_the_template_provider_has_to_be_deliberate() -> None:
    settings = Settings.load(
        {"PROVIDERS": "groq", "GROQ_API_KEY": "k", "ALLOW_NO_TEMPLATE": "1"}
    )

    assert settings.provider_names == ("groq",)


def test_a_missing_key_is_a_startup_error() -> None:
    with pytest.raises(ConfigError, match="GROQ_API_KEY"):
        Settings.load({"PROVIDERS": "groq"})


def test_an_unknown_provider_is_a_startup_error() -> None:
    with pytest.raises(ConfigError, match="unknown provider"):
        Settings.load({"PROVIDERS": "some-startup-that-shut-down"})


def test_the_error_lists_the_providers_that_exist() -> None:
    with pytest.raises(ConfigError) as excinfo:
        Settings.load({"PROVIDERS": "nope"})

    assert "openrouter" in str(excinfo.value)


def test_the_model_can_be_overridden_per_provider() -> None:
    settings = Settings.load(
        {"PROVIDERS": "groq", "GROQ_API_KEY": "k", "GROQ_MODEL": "something-else"}
    )

    assert settings.models["groq"] == "something-else"


def test_a_default_model_is_used_when_none_is_given() -> None:
    settings = Settings.load({"PROVIDERS": "groq", "GROQ_API_KEY": "k"})

    assert settings.models["groq"]


def test_build_chain_produces_the_providers_in_order() -> None:
    settings = Settings.load({"PROVIDERS": "groq", "GROQ_API_KEY": "k"})

    chain = build_chain(settings)

    assert [p.name for p in chain.providers] == ["groq", "template"]


def test_build_chain_carries_the_breaker_settings() -> None:
    settings = Settings.load({"BREAKER_THRESHOLD": "7", "BREAKER_COOLDOWN": "15"})

    chain = build_chain(settings)

    assert chain.breaker.threshold == 7
    assert chain.breaker.cooldown == 15.0


def test_blank_provider_entries_are_ignored() -> None:
    settings = Settings.load({"PROVIDERS": " template , "})

    assert settings.provider_names == ("template",)
