"""Models that don't call anything.

These exist so the rest of the harness is testable offline, and so you can
sanity check a task's validators before spending money on it.
"""

from __future__ import annotations

import asyncio
import inspect
import random
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ..errors import ModelError
from ..types import Completion, Message, Usage
from .base import BaseModel, SamplingParams, register_provider

__all__ = ["EchoModel", "ScriptedModel", "FunctionModel", "FlakyModel"]


def _rough_tokens(text: str) -> int:
    """Not a tokenizer. Close enough to make usage numbers non-zero in tests."""
    return max(1, len(text) // 4)


def _usage(messages: Sequence[Message], output: str) -> Usage:
    prompt = sum(_rough_tokens(m.content) for m in messages)
    return Usage(input_tokens=prompt, output_tokens=_rough_tokens(output))


class EchoModel(BaseModel):
    """Returns the last user message back, optionally wrapped."""

    def __init__(self, name: str = "mock-echo", *, template: str = "{input}", **kw: Any):
        super().__init__(name, **kw)
        self.template = template

    async def _complete(
        self, messages: Sequence[Message], params: SamplingParams
    ) -> Completion:
        last = next(
            (m.content for m in reversed(messages) if m.role == "user"),
            "",
        )
        text = self.template.format(input=last)
        return Completion(text=text, model=self.name, usage=_usage(messages, text))


class FunctionModel(BaseModel):
    """Wraps a function ``(messages) -> str``. Sync or async."""

    def __init__(
        self,
        fn: Callable[[Sequence[Message]], Any],
        name: str = "mock-fn",
        **kw: Any,
    ):
        super().__init__(name, **kw)
        self.fn = fn

    async def _complete(
        self, messages: Sequence[Message], params: SamplingParams
    ) -> Completion:
        out = self.fn(messages)
        if inspect.isawaitable(out):
            out = await out
        if isinstance(out, Completion):
            return out
        text = str(out)
        return Completion(text=text, model=self.name, usage=_usage(messages, text))


class ScriptedModel(BaseModel):
    """Replays canned answers.

    Give it a list (consumed in order) or a mapping from the last user message
    to the reply. Useful for pinning a regression test to a specific bad
    output you saw in production.
    """

    def __init__(
        self,
        script: Sequence[str] | Mapping[str, str],
        name: str = "mock-scripted",
        *,
        default: str | None = None,
        strict: bool = True,
        **kw: Any,
    ):
        super().__init__(name, **kw)
        self.script = script
        self.default = default
        self.strict = strict
        self._cursor = 0
        self._lock = asyncio.Lock()

    async def _next_text(self, messages: Sequence[Message]) -> str:
        if isinstance(self.script, Mapping):
            key = next((m.content for m in reversed(messages) if m.role == "user"), "")
            if key in self.script:
                return self.script[key]
            if self.default is not None:
                return self.default
            if self.strict:
                raise ModelError(
                    f"scripted model has no reply for {key!r}", model=self.name
                )
            return ""

        async with self._lock:
            if self._cursor >= len(self.script):
                if self.default is not None:
                    return self.default
                if self.strict:
                    raise ModelError(
                        f"scripted model ran out of replies after {self._cursor}",
                        model=self.name,
                    )
                return ""
            text = self.script[self._cursor]
            self._cursor += 1
            return text

    async def _complete(
        self, messages: Sequence[Message], params: SamplingParams
    ) -> Completion:
        text = await self._next_text(messages)
        return Completion(
            text=text,
            model=self.name,
            usage=_usage(messages, text),
            stop_reason="end_turn",
        )

    def reset(self) -> None:
        self._cursor = 0


class FlakyModel(BaseModel):
    """Wraps another model and fails a fraction of calls. For retry tests."""

    def __init__(
        self,
        inner: BaseModel,
        *,
        failure_rate: float = 0.5,
        seed: int | None = 0,
        retryable: bool = True,
    ):
        super().__init__(f"flaky:{inner.name}")
        self.inner = inner
        self.failure_rate = failure_rate
        self.retryable = retryable
        self._rng = random.Random(seed)

    async def _complete(
        self, messages: Sequence[Message], params: SamplingParams
    ) -> Completion:
        if self._rng.random() < self.failure_rate:
            raise ModelError(
                "synthetic failure", model=self.name, retryable=self.retryable
            )
        return await self.inner._complete(messages, params)


def _factory(model_id: str, **kwargs: Any) -> BaseModel:
    """Resolve ``mock:echo`` / ``mock:scripted`` style specs."""
    kind = model_id or "echo"
    if kind in ("echo", "mock", "mock-echo"):
        return EchoModel(**kwargs)
    raise ModelError(
        f"unknown mock model {model_id!r}; construct ScriptedModel/FunctionModel directly"
    )


register_provider("mock", _factory)
