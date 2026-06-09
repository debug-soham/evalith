"""The model contract and the registry that resolves names to adapters.

A model is anything with a ``name`` and an async ``generate(messages)`` that
returns a :class:`~evalith.types.Completion`. Providers are registered lazily
so importing evalith does not import every SDK you have installed.
"""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol, runtime_checkable

from ..errors import ConfigError
from ..types import Completion, Message

__all__ = [
    "BaseModel",
    "Model",
    "SamplingParams",
    "known_providers",
    "register_provider",
    "resolve_model",
]


@dataclass(frozen=True, slots=True)
class SamplingParams:
    """Decoding knobs. ``None`` means "whatever the provider defaults to"."""

    temperature: float | None = 0.0
    max_tokens: int | None = 1024
    top_p: float | None = None
    stop: tuple[str, ...] = ()
    seed: int | None = None

    def merged(self, **overrides: Any) -> SamplingParams:
        clean = {k: v for k, v in overrides.items() if v is not None}
        if "stop" in clean:
            clean["stop"] = tuple(clean["stop"])
        return replace(self, **clean)


@runtime_checkable
class Model(Protocol):
    """Structural type for models."""

    name: str

    async def generate(
        self, messages: Sequence[Message], **params: Any
    ) -> Completion: ...


class BaseModel(ABC):
    """Convenience base: handles timing, param merging and a sync entrypoint."""

    def __init__(self, name: str, *, params: SamplingParams | None = None, **defaults: Any):
        self.name = name
        self.params = (params or SamplingParams()).merged(**defaults)

    @abstractmethod
    async def _complete(
        self, messages: Sequence[Message], params: SamplingParams
    ) -> Completion:
        """Do the actual call. Subclasses implement this, not ``generate``."""

    async def generate(self, messages: Sequence[Message], **overrides: Any) -> Completion:
        params = self.params.merged(**overrides)
        started = time.perf_counter()
        completion = await self._complete(list(messages), params)
        if not completion.latency_ms:
            completion.latency_ms = (time.perf_counter() - started) * 1000
        if not completion.model:
            completion.model = self.name
        return completion

    def generate_sync(self, messages: Sequence[Message], **overrides: Any) -> Completion:
        """Blocking convenience wrapper. Not usable from inside a loop."""
        return asyncio.run(self.generate(messages, **overrides))

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name!r})"


ProviderFactory = Callable[..., Model]
_PROVIDERS: dict[str, ProviderFactory] = {}
# Prefix -> provider, used when someone passes a bare model id.
_PREFIXES: list[tuple[str, str]] = [
    ("claude-", "anthropic"),
    ("gpt-", "openai"),
    ("o1-", "openai"),
    ("o3-", "openai"),
    ("mock", "mock"),
]


def register_provider(name: str, factory: ProviderFactory) -> None:
    """Register a provider under ``name`` for use in ``provider:model`` specs."""
    _PROVIDERS[name] = factory


def known_providers() -> list[str]:
    return sorted(_PROVIDERS)


def _provider_for(model_id: str) -> str:
    for prefix, provider in _PREFIXES:
        if model_id.startswith(prefix):
            return provider
    raise ConfigError(
        f"cannot tell which provider serves {model_id!r}; "
        "write it as 'provider:model', e.g. 'anthropic:claude-sonnet-4-20250514'"
    )


class ModelImportError(ConfigError):
    """The provider module exists but its SDK is missing."""


def _load_builtin(provider: str) -> None:
    """Import a built-in provider module on first use."""
    import importlib

    if provider in _PROVIDERS:
        return
    try:
        importlib.import_module(f"evalith.models.{provider}")
    except ModelImportError:
        raise
    except ImportError as exc:
        raise ConfigError(
            f"provider {provider!r} is not available: {exc}. "
            f"Try: uv add 'evalith[{provider}]'"
        ) from exc


def resolve_model(spec: str | Model, **kwargs: Any) -> Model:
    """Turn ``"anthropic:claude-sonnet-4-20250514"`` into a usable model.

    Already-constructed models pass straight through, so callers can hand the
    runner either a string or their own adapter.
    """
    if not isinstance(spec, str):
        if not hasattr(spec, "generate"):
            raise ConfigError(f"{spec!r} is not a model: no generate() method")
        return spec

    if ":" in spec:
        provider, _, model_id = spec.partition(":")
    else:
        model_id = spec
        provider = _provider_for(spec)

    _load_builtin(provider)
    factory = _PROVIDERS.get(provider)
    if factory is None:
        raise ConfigError(
            f"unknown provider {provider!r}; known: {', '.join(known_providers()) or 'none'}"
        )
    return factory(model_id, **kwargs)
