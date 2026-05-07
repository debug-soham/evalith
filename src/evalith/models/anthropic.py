"""Anthropic adapter.

Requires the ``anthropic`` extra. The SDK is imported at construction time,
not at module import, so a missing key only breaks runs that need it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ..errors import ModelError, RateLimitError
from ..types import Completion, Message, Usage
from .base import BaseModel, ModelImportError, SamplingParams, register_provider

__all__ = ["AnthropicModel"]


def _import_sdk():
    try:
        import anthropic
    except ImportError as exc:  # pragma: no cover - depends on install
        raise ModelImportError(
            "the anthropic SDK is not installed; try: uv add 'evalith[anthropic]'"
        ) from exc
    return anthropic


def _split_system(messages: Sequence[Message]) -> tuple[str | None, list[dict[str, str]]]:
    """Anthropic takes the system prompt out of band."""
    system_parts = [m.content for m in messages if m.role == "system"]
    turns = [m.to_dict() for m in messages if m.role != "system"]
    system = "\n\n".join(system_parts) if system_parts else None
    return system, turns


def _text_of(response: Any) -> str:
    chunks = []
    for block in getattr(response, "content", []) or []:
        if getattr(block, "type", None) == "text":
            chunks.append(block.text)
    return "".join(chunks)


class AnthropicModel(BaseModel):
    def __init__(
        self,
        name: str = "claude-sonnet-4-20250514",
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 0,
        client: Any = None,
        **kw: Any,
    ):
        super().__init__(name, **kw)
        if client is not None:
            self.client = client
        else:
            anthropic = _import_sdk()
            # max_retries=0 by default: the runner owns retry policy, and two
            # layers of backoff makes timing impossible to reason about.
            self.client = anthropic.AsyncAnthropic(
                api_key=api_key,
                base_url=base_url,
                timeout=timeout,
                max_retries=max_retries,
            )

    async def _complete(
        self, messages: Sequence[Message], params: SamplingParams
    ) -> Completion:
        anthropic = _import_sdk()
        system, turns = _split_system(messages)
        if not turns:
            raise ModelError("no user turns to send", model=self.name)

        kwargs: dict[str, Any] = {
            "model": self.name,
            "messages": turns,
            "max_tokens": params.max_tokens or 1024,
        }
        if system is not None:
            kwargs["system"] = system
        if params.temperature is not None:
            kwargs["temperature"] = params.temperature
        if params.top_p is not None:
            kwargs["top_p"] = params.top_p
        if params.stop:
            kwargs["stop_sequences"] = list(params.stop)

        try:
            response = await self.client.messages.create(**kwargs)
        except anthropic.RateLimitError as exc:
            retry_after = None
            headers = getattr(getattr(exc, "response", None), "headers", {}) or {}
            if "retry-after" in headers:
                try:
                    retry_after = float(headers["retry-after"])
                except (TypeError, ValueError):
                    retry_after = None
            raise RateLimitError(str(exc), model=self.name, retry_after=retry_after) from exc
        except (anthropic.APIConnectionError, anthropic.APITimeoutError) as exc:
            raise ModelError(str(exc), model=self.name, retryable=True) from exc
        except anthropic.APIStatusError as exc:
            retryable = exc.status_code >= 500 or exc.status_code == 429
            raise ModelError(
                f"{exc.status_code}: {exc}", model=self.name, retryable=retryable
            ) from exc

        usage = Usage(
            input_tokens=getattr(response.usage, "input_tokens", 0),
            output_tokens=getattr(response.usage, "output_tokens", 0),
        )
        return Completion(
            text=_text_of(response),
            model=getattr(response, "model", self.name),
            usage=usage,
            stop_reason=getattr(response, "stop_reason", None),
            raw=response,
        )


register_provider("anthropic", AnthropicModel)
