"""Task definition and dataset loading.

A :class:`Task` is three things: where the samples come from, how to turn a
sample into a prompt, and how to grade the answer. Everything else (which
model, how much concurrency, where results go) belongs to the runner.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import ConfigError
from .types import Message, Sample
from .validators.base import ValidatorFn, validator_name

__all__ = ["Task", "load_jsonl", "samples_from_records"]

SampleSource = Sequence[Sample] | Callable[[], Iterable[Sample]]
PromptFn = Callable[[Sample], str | Sequence[Message]]


def samples_from_records(
    records: Iterable[dict[str, Any]],
    *,
    input_key: str = "input",
    target_key: str = "target",
    id_key: str = "id",
) -> list[Sample]:
    """Turn dicts into samples, keeping unclaimed keys as metadata."""
    samples: list[Sample] = []
    for i, record in enumerate(records):
        if input_key not in record:
            raise ConfigError(
                f"record {i} has no {input_key!r} key (keys: {sorted(record)})"
            )
        rest = {k: v for k, v in record.items() if k not in (input_key, target_key, id_key)}
        tags = rest.pop("tags", ())
        if isinstance(tags, str):
            tags = (tags,)
        raw_input = record[input_key]
        if isinstance(raw_input, list):
            parsed: str | list[Message] = [
                Message(m["role"], m["content"]) for m in raw_input
            ]
        else:
            parsed = str(raw_input)
        kwargs: dict[str, Any] = {
            "input": parsed,
            "target": record.get(target_key),
            "metadata": rest,
            "tags": tuple(tags),
        }
        if id_key in record:
            kwargs["id"] = str(record[id_key])
        samples.append(Sample(**kwargs))
    return samples


def load_jsonl(path: str | Path, **kwargs: Any) -> list[Sample]:
    """Read a .jsonl dataset off disk. Blank lines are skipped."""
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"dataset not found: {path}")
    records = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ConfigError(f"{path}:{lineno}: invalid JSON ({exc.msg})") from exc
    return samples_from_records(records, **kwargs)


@dataclass
class Task:
    """One eval: a dataset, a prompt, and a list of validators."""

    name: str
    samples: SampleSource
    validators: Sequence[ValidatorFn] = ()
    system: str | None = None
    prompt: str | PromptFn | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ConfigError("task needs a name")
        if not self.validators:
            raise ConfigError(
                f"task {self.name!r} has no validators, so it cannot score anything"
            )
        seen: set[str] = set()
        for v in self.validators:
            if not callable(v):
                raise ConfigError(
                    f"task {self.name!r}: validator {v!r} is not callable"
                )
            vname = validator_name(v)
            if vname in seen:
                raise ConfigError(
                    f"task {self.name!r}: two validators are both named {vname!r}; "
                    "use @validator('...') to give them distinct names"
                )
            seen.add(vname)

    @classmethod
    def from_jsonl(
        cls,
        path: str | Path,
        *,
        name: str | None = None,
        validators: Sequence[ValidatorFn] = (),
        system: str | None = None,
        prompt: str | PromptFn | None = None,
        **load_kwargs: Any,
    ) -> Task:
        """Build a task straight from a .jsonl file."""
        path = Path(path)
        return cls(
            name=name or path.stem,
            samples=load_jsonl(path, **load_kwargs),
            validators=validators,
            system=system,
            prompt=prompt,
            metadata={"source": str(path)},
        )

    def load(self) -> list[Sample]:
        """Materialise the dataset."""
        source = self.samples() if callable(self.samples) else self.samples
        samples = list(source)
        if not samples:
            raise ConfigError(f"task {self.name!r} produced zero samples")
        ids = [s.id for s in samples]
        if len(set(ids)) != len(ids):
            raise ConfigError(f"task {self.name!r} has duplicate sample ids")
        return samples

    def render(self, sample: Sample) -> list[Message]:
        """Turn a sample into the messages we actually send."""
        if self.prompt is None:
            return sample.messages(system=self.system)

        if callable(self.prompt):
            rendered = self.prompt(sample)
        else:
            rendered = self.prompt.format(
                input=sample.input,
                target=sample.target,
                id=sample.id,
                **sample.metadata,
            )

        if isinstance(rendered, str):
            turns = [Message("user", rendered)]
        else:
            turns = list(rendered)
        if self.system is not None and not any(m.role == "system" for m in turns):
            turns.insert(0, Message("system", self.system))
        return turns

    def subset(self, n: int, *, seed: int | None = 0) -> Task:
        """A copy of this task with at most ``n`` samples.

        Handy for smoke tests. With a seed the choice is stable across runs,
        which matters if you're comparing two models.
        """
        samples = self.load()
        if n >= len(samples):
            picked = samples
        elif seed is None:
            picked = samples[:n]
        else:
            picked = random.Random(seed).sample(samples, n)
        return Task(
            name=self.name,
            samples=picked,
            validators=self.validators,
            system=self.system,
            prompt=self.prompt,
            metadata={**self.metadata, "subset": n, "subset_seed": seed},
        )

    def filter(self, predicate: Callable[[Sample], bool]) -> Task:
        """A copy of this task keeping only samples matching ``predicate``."""
        return Task(
            name=self.name,
            samples=[s for s in self.load() if predicate(s)],
            validators=self.validators,
            system=self.system,
            prompt=self.prompt,
            metadata=dict(self.metadata),
        )

    def __len__(self) -> int:
        if callable(self.samples):
            return len(self.load())
        return len(self.samples)
