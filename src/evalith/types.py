"""Core data types shared across the harness.

Everything here is a plain dataclass. No pydantic, no ORM, no inheritance
hierarchy you have to learn. If you want to serialise a result, call
``to_dict()`` and hand it to ``json.dumps``.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["system", "user", "assistant"]

__all__ = [
    "Completion",
    "Message",
    "RunResult",
    "Sample",
    "SampleResult",
    "Score",
    "Usage",
]


def _new_id() -> str:
    return uuid.uuid4().hex[:12]


@dataclass(frozen=True, slots=True)
class Message:
    """One turn of a conversation."""

    role: Role
    content: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(slots=True)
class Sample:
    """A single eval item: an input, and whatever we need to grade it."""

    input: str | Sequence[Message]
    target: Any = None
    id: str = field(default_factory=_new_id)
    metadata: dict[str, Any] = field(default_factory=dict)
    tags: tuple[str, ...] = ()

    def messages(self, system: str | None = None) -> list[Message]:
        """Normalise ``input`` into a message list."""
        if isinstance(self.input, str):
            turns = [Message("user", self.input)]
        else:
            turns = list(self.input)
        if system is not None and not any(m.role == "system" for m in turns):
            turns.insert(0, Message("system", system))
        return turns

    def to_dict(self) -> dict[str, Any]:
        if isinstance(self.input, str):
            payload: Any = self.input
        else:
            payload = [m.to_dict() for m in self.input]
        return {
            "id": self.id,
            "input": payload,
            "target": self.target,
            "metadata": dict(self.metadata),
            "tags": list(self.tags),
        }


@dataclass(frozen=True, slots=True)
class Usage:
    """Token counts, when the provider bothers to tell us."""

    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass(slots=True)
class Completion:
    """What a model gave back."""

    text: str
    model: str = ""
    usage: Usage = field(default_factory=Usage)
    stop_reason: str | None = None
    latency_ms: float = 0.0
    raw: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "model": self.model,
            "usage": self.usage.to_dict(),
            "stop_reason": self.stop_reason,
            "latency_ms": round(self.latency_ms, 2),
        }


@dataclass(slots=True)
class Score:
    """The verdict of one validator on one sample.

    ``value`` is always a float in [0, 1] so that scores from different
    validators can be averaged without anyone having to think about it.
    ``passed`` is the boolean reading, which defaults to ``value == 1.0``
    but validators are free to set their own threshold.
    """

    name: str
    value: float
    passed: bool | None = None
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.value = float(self.value)
        if not 0.0 <= self.value <= 1.0:
            raise ValueError(
                f"score {self.name!r} must be in [0, 1], got {self.value}"
            )
        if self.passed is None:
            self.passed = self.value == 1.0

    @classmethod
    def boolean(cls, name: str, ok: bool, reason: str = "", **details: Any) -> Score:
        return cls(name, 1.0 if ok else 0.0, ok, reason, details)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "passed": self.passed,
            "reason": self.reason,
            "details": self.details,
        }


@dataclass(slots=True)
class SampleResult:
    """Everything that happened for one sample."""

    sample: Sample
    completion: Completion | None = None
    scores: list[Score] = field(default_factory=list)
    error: str | None = None
    duration_ms: float = 0.0
    cached: bool = False

    @property
    def passed(self) -> bool:
        """A sample passes only if it ran and every validator passed."""
        if self.error is not None or not self.scores:
            return False
        return all(bool(s.passed) for s in self.scores)

    @property
    def value(self) -> float:
        """Mean of the validator scores, 0.0 if the sample errored."""
        if self.error is not None or not self.scores:
            return 0.0
        return sum(s.value for s in self.scores) / len(self.scores)

    def score(self, name: str) -> Score | None:
        for s in self.scores:
            if s.name == name:
                return s
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample": self.sample.to_dict(),
            "completion": self.completion.to_dict() if self.completion else None,
            "scores": [s.to_dict() for s in self.scores],
            "error": self.error,
            "passed": self.passed,
            "value": self.value,
            "cached": self.cached,
            "duration_ms": round(self.duration_ms, 2),
        }


@dataclass(slots=True)
class RunResult:
    """The output of running one task against one model."""

    task: str
    model: str
    results: list[SampleResult] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    finished_at: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.results)

    def __iter__(self):
        return iter(self.results)

    @property
    def accuracy(self) -> float:
        """Fraction of samples where every validator passed."""
        if not self.results:
            return 0.0
        return sum(1 for r in self.results if r.passed) / len(self.results)

    @property
    def mean_score(self) -> float:
        """Mean of per-sample mean scores. Partial credit shows up here."""
        if not self.results:
            return 0.0
        return sum(r.value for r in self.results) / len(self.results)

    @property
    def errors(self) -> list[SampleResult]:
        return [r for r in self.results if r.error is not None]

    @property
    def usage(self) -> Usage:
        total = Usage()
        for r in self.results:
            if r.completion is not None:
                total = total + r.completion.usage
        return total

    @property
    def duration_s(self) -> float:
        end = self.finished_at or time.time()
        return max(0.0, end - self.started_at)

    @property
    def cache_hits(self) -> int:
        return sum(1 for r in self.results if r.cached)

    def by_validator(self) -> dict[str, float]:
        """Mean score per validator name, across samples that produced it."""
        buckets: dict[str, list[float]] = {}
        for r in self.results:
            for s in r.scores:
                buckets.setdefault(s.name, []).append(s.value)
        return {k: sum(v) / len(v) for k, v in buckets.items()}

    def filter(self, *, tag: str | None = None, passed: bool | None = None) -> list[SampleResult]:
        out = self.results
        if tag is not None:
            out = [r for r in out if tag in r.sample.tags]
        if passed is not None:
            out = [r for r in out if r.passed is passed]
        return out

    def to_dict(self, *, include_samples: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "task": self.task,
            "model": self.model,
            "n": len(self.results),
            "accuracy": self.accuracy,
            "mean_score": self.mean_score,
            "errors": len(self.errors),
            "by_validator": self.by_validator(),
            "cache_hits": self.cache_hits,
            "usage": self.usage.to_dict(),
            "duration_s": round(self.duration_s, 2),
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "metadata": dict(self.metadata),
        }
        if include_samples:
            payload["results"] = [r.to_dict() for r in self.results]
        return payload
