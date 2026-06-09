"""The validator contract.

A validator is anything callable that takes ``(sample, completion)`` and comes
back with a :class:`~evalith.types.Score`, a list of them, or ``None`` to mean
"I have no opinion about this sample". Plain functions are fine:

    @validator("mentions_year")
    def mentions_year(sample, completion):
        return Score.boolean("mentions_year", "2025" in completion.text)

Validators may be ``async def``; the runner awaits them.
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Protocol, runtime_checkable

from ..errors import ValidationError
from ..types import Completion, Sample, Score

__all__ = [
    "Validator",
    "ValidatorFn",
    "as_scores",
    "call_validator",
    "validator",
    "validator_name",
]

ScoreLike = Score | Sequence[Score] | bool | float | None
ValidatorFn = Callable[[Sample, Completion], ScoreLike | Awaitable[ScoreLike]]


@runtime_checkable
class Validator(Protocol):
    """Structural type for validators. You rarely need to subclass this."""

    name: str

    def __call__(
        self, sample: Sample, completion: Completion
    ) -> ScoreLike | Awaitable[ScoreLike]: ...


def validator_name(fn: Any) -> str:
    """Best effort name for whatever someone passed as a validator."""
    for attr in ("name", "__name__"):
        value = getattr(fn, attr, None)
        if isinstance(value, str) and value:
            return value
    return type(fn).__name__


def validator(name: str) -> Callable[[ValidatorFn], ValidatorFn]:
    """Attach a stable name to a validator function.

    Without this the runner falls back to ``__name__``, which is fine until
    you build validators with closures and they are all called ``inner``.
    """

    def decorate(fn: ValidatorFn) -> ValidatorFn:
        fn.name = name  # type: ignore[attr-defined]
        return fn

    return decorate


def as_scores(result: ScoreLike, *, name: str) -> list[Score]:
    """Coerce whatever a validator returned into a list of scores."""
    if result is None:
        return []
    if isinstance(result, Score):
        return [result]
    if isinstance(result, bool):
        return [Score.boolean(name, result)]
    if isinstance(result, (int, float)):
        return [Score(name, float(result))]
    if isinstance(result, Sequence):
        scores: list[Score] = []
        for item in result:
            if not isinstance(item, Score):
                raise ValidationError(
                    f"validator {name!r} returned a sequence containing "
                    f"{type(item).__name__}, expected Score"
                )
            scores.append(item)
        return scores
    raise ValidationError(
        f"validator {name!r} returned {type(result).__name__}, "
        "expected Score, list[Score], bool, float or None"
    )


async def call_validator(
    fn: ValidatorFn, sample: Sample, completion: Completion
) -> list[Score]:
    """Invoke a validator, awaiting it if needed, and normalise the result."""
    name = validator_name(fn)
    out = fn(sample, completion)
    if inspect.isawaitable(out):
        out = await out
    return as_scores(out, name=name)
