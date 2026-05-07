"""OpenAI adapter (chat completions).

Requires the ``openai`` extra. Also works against anything that speaks the
same API if you pass ``base_url`` - vLLM, Together, OpenRouter, Ollama.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ..errors import ModelError, RateLimitError
from ..types import Completion, Message, Usage
from .base import BaseModel, ModelImportError, SamplingParams, register_provider

__all__ = ["OpenAIModel"]

# Reasoning models reject `temperature` and renamed the token budget.
_REASONING_PREFIXES = ("o1", "o3", "o4", "gpt-5")


def _import_sdk():
    try:
        import openai
    except ImportError as exc:  # pragma: no cover - depends on install
        raise ModelImportError(
            "the openai SDK is not installed; try: uv add 'evalith[openai]'"
        ) from exc
    return openai


class OpenAIModel(BaseModel):
    def __init__(
        self,
        name: str = "gpt-4o-mini",
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 0,
        client: Any = None,
        **kw: Any,
    ):
        super().__init__(name, **kw)
        self.is_reasoning = name.startswith(_REASONING_PREFIXES)
        if client is not None:
            self.client = client
        else:
            openai = _import_sdk()
            self.client = openai.AsyncOpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=timeout,
                max_retries=max_retries,
            )

    def _build_kwargs(
        self, messages: Sequence[Message], params: SamplingParams
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.name,
            "messages": [m.to_dict() for m in messages],
        }
        if params.max_tokens is not None:
            key = "max_completion_tokens" if self.is_reasoning else "max_tokens"
            kwargs[key] = params.max_tokens
        if params.temperature is not None and not self.is_reasoning:
            kwargs["temperature"] = params.temperature
        if params.top_p is not None and not self.is_reasoning:
            kwargs["top_p"] = params.top_p
        if params.stop:
            kwargs["stop"] = list(params.stop)
        if params.seed is not None:
            kwargs["seed"] = params.seed
        return kwargs

    async def _complete(
        self, messages: Sequence[Message], params: SamplingParams
    ) -> Completion:
        openai = _import_sdk()
        kwargs = self._build_kwargs(messages, params)

        try:
            response = await self.client.chat.completions.create(**kwargs)
        except openai.RateLimitError as exc:
            raise RateLimitError(str(exc), model=self.name) from exc
        except (openai.APIConnectionError, openai.APITimeoutError) as exc:
            raise ModelError(str(exc), model=self.name, retryable=True) from exc
        except openai.APIStatusError as exc:
            retryable = exc.status_code >= 500 or exc.status_code == 429
            raise ModelError(
                f"{exc.status_code}: {exc}", model=self.name, retryable=retryable
            ) from exc

        if not response.choices:
            raise ModelError("response had no choices", model=self.name)
        choice = response.choices[0]

        raw_usage = getattr(response, "usage", None)
        usage = Usage(
            input_tokens=getattr(raw_usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(raw_usage, "completion_tokens", 0) or 0,
        )
        return Completion(
            text=choice.message.content or "",
            model=getattr(response, "model", self.name),
            usage=usage,
            stop_reason=choice.finish_reason,
            raw=response,
        )


register_provider("openai", OpenAIModel)
