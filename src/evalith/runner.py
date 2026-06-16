"""The runner: takes a task and a model, gives back a RunResult.

Design notes, because people keep asking:

* One sample never takes another one down. A model error, a timeout, a
  validator that raises - all of it lands in ``SampleResult.error`` and the
  run keeps going. ``fail_fast=True`` if you disagree.
* Retries live here, not in the provider SDKs, so there is exactly one place
  where backoff happens.
* Results come back in dataset order no matter what order they finished in.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from .cache import Cache, cache_key
from .errors import ConfigError, EvalithError, ModelError
from .models.base import Model, resolve_model
from .task import Task
from .types import Completion, Message, RunResult, Sample, SampleResult
from .validators.base import ValidatorFn, call_validator, validator_name

__all__ = ["RunConfig", "arun", "compare", "run"]

ProgressFn = Callable[["Progress"], None]


@dataclass(slots=True)
class Progress:
    """Handed to the progress callback after each sample settles."""

    done: int
    total: int
    result: SampleResult

    @property
    def fraction(self) -> float:
        return self.done / self.total if self.total else 1.0


@dataclass
class RunConfig:
    """Knobs for a run. All of them have defaults that are fine."""

    concurrency: int = 8
    max_retries: int = 3
    backoff_base: float = 0.5
    backoff_max: float = 30.0
    sample_timeout_s: float | None = 300.0
    fail_fast: bool = False
    progress: ProgressFn | None = None
    cache: Cache | None = None
    sampling: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.concurrency < 1:
            raise ConfigError("concurrency must be >= 1")
        if self.max_retries < 0:
            raise ConfigError("max_retries must be >= 0")

    def backoff_for(self, attempt: int, retry_after: float | None = None) -> float:
        """Exponential backoff with full jitter, or whatever the server said."""
        if retry_after is not None:
            return min(retry_after, self.backoff_max)
        ceiling = min(self.backoff_base * (2**attempt), self.backoff_max)
        return random.uniform(0, ceiling)


async def _generate(
    model: Model,
    messages: Sequence[Message],
    config: RunConfig,
) -> tuple[Completion, bool]:
    """Fetch a completion, from the cache if we have one. Returns (it, hit)."""
    if config.cache is None:
        return await _generate_with_retry(model, messages, config), False

    key = cache_key(getattr(model, "name", ""), messages, config.sampling)
    cached = await config.cache.get(key)
    if cached is not None:
        return cached, True

    completion = await _generate_with_retry(model, messages, config)
    await config.cache.set(key, completion)
    return completion, False


async def _generate_with_retry(
    model: Model,
    messages: Sequence[Any],
    config: RunConfig,
) -> Completion:
    """Call the model, retrying the failures that are worth retrying."""
    last: Exception | None = None

    for attempt in range(config.max_retries + 1):
        try:
            coro = model.generate(messages, **config.sampling)
            if config.sample_timeout_s is not None:
                return await asyncio.wait_for(coro, timeout=config.sample_timeout_s)
            return await coro
        except asyncio.CancelledError:
            raise
        except TimeoutError as exc:
            last = ModelError(
                f"model call exceeded {config.sample_timeout_s}s",
                model=getattr(model, "name", ""),
                retryable=True,
            )
            last.__cause__ = exc
        except ModelError as exc:
            last = exc
            if not exc.retryable:
                raise
        # Provider SDKs raise anything at all; whatever it is, it belongs in
        # this sample's error field rather than killing the run.
        except Exception as exc:  # noqa: BLE001
            last = exc

        if attempt < config.max_retries:
            retry_after = getattr(last, "retry_after", None)
            await asyncio.sleep(config.backoff_for(attempt, retry_after))

    assert last is not None
    raise last


async def _score(
    sample: Sample,
    completion: Completion,
    validators: Sequence[ValidatorFn],
) -> tuple[list[Any], str | None]:
    """Run every validator. One failing validator does not skip the rest."""
    scores: list[Any] = []
    problems: list[str] = []
    for fn in validators:
        name = validator_name(fn)
        try:
            scores.extend(await call_validator(fn, sample, completion))
        except asyncio.CancelledError:
            raise
        # Validators are user code. A broken one is a failed sample, not a
        # failed run, and the other validators still get their turn.
        except Exception as exc:  # noqa: BLE001
            problems.append(f"{name}: {type(exc).__name__}: {exc}")
    return scores, "; ".join(problems) if problems else None


async def _run_one(
    task: Task,
    model: Model,
    sample: Sample,
    config: RunConfig,
) -> SampleResult:
    started = time.perf_counter()
    result = SampleResult(sample=sample)
    try:
        messages = task.render(sample)
        result.completion, cached = await _generate(model, messages, config)
        if cached:
            result.cached = True
        result.scores, problem = await _score(sample, result.completion, task.validators)
        if problem:
            result.error = problem
    except asyncio.CancelledError:
        raise
    # The last line of defence: one sample never takes down the run.
    except Exception as exc:  # noqa: BLE001
        result.error = f"{type(exc).__name__}: {exc}"
    result.duration_ms = (time.perf_counter() - started) * 1000
    return result


_CONFIG_FIELDS = frozenset(
    {
        "concurrency",
        "max_retries",
        "backoff_base",
        "backoff_max",
        "sample_timeout_s",
        "fail_fast",
        "progress",
        "cache",
    }
)


def _apply_overrides(config: RunConfig, overrides: dict[str, Any]) -> RunConfig:
    """Keyword overrides: known names tune the config, the rest are sampling."""
    if not overrides:
        return config
    overrides = dict(overrides)
    explicit_sampling = overrides.pop("sampling", {})
    changes = {k: v for k, v in overrides.items() if k in _CONFIG_FIELDS}
    extra = {k: v for k, v in overrides.items() if k not in _CONFIG_FIELDS}
    sampling = {**config.sampling, **explicit_sampling, **extra}
    return replace(config, **changes, sampling=sampling)


async def arun(
    task: Task,
    model: str | Model,
    config: RunConfig | None = None,
    **overrides: Any,
) -> RunResult:
    """Run ``task`` against ``model``.

    ``overrides`` are applied to the config, so the common case stays short:

        await arun(task, "mock:echo", concurrency=16, max_retries=0)
    """
    config = _apply_overrides(config or RunConfig(), overrides)
    resolved = resolve_model(model)
    samples = task.load()
    run_result = RunResult(
        task=task.name,
        model=getattr(resolved, "name", str(model)),
        metadata={**task.metadata, "concurrency": config.concurrency},
    )

    semaphore = asyncio.Semaphore(config.concurrency)
    slots: list[SampleResult | None] = [None] * len(samples)
    done = 0
    lock = asyncio.Lock()

    async def worker(index: int, sample: Sample) -> None:
        nonlocal done
        async with semaphore:
            result = await _run_one(task, resolved, sample, config)
        slots[index] = result
        async with lock:
            done += 1
            if config.progress is not None:
                config.progress(Progress(done, len(samples), result))
        if config.fail_fast and result.error is not None:
            raise EvalithError(
                f"sample {sample.id} failed and fail_fast is on: {result.error}"
            )

    tasks = [asyncio.create_task(worker(i, s)) for i, s in enumerate(samples)]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    finally:
        run_result.results = [r for r in slots if r is not None]
        run_result.finished_at = time.time()

    return run_result


def run(
    task: Task,
    model: str | Model,
    config: RunConfig | None = None,
    **overrides: Any,
) -> RunResult:
    """Blocking version of :func:`arun`. Not callable from inside a loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(arun(task, model, config, **overrides))
    raise EvalithError(
        "run() was called from inside a running event loop; use `await arun(...)`"
    )


async def compare(
    task: Task,
    models: Sequence[str | Model],
    config: RunConfig | None = None,
    **overrides: Any,
) -> dict[str, RunResult]:
    """Run the same task against several models, one after another.

    Sequential on purpose: running them in parallel just means every provider
    rate limits you at once and the latency numbers become meaningless.
    """
    out: dict[str, RunResult] = {}
    for model in models:
        result = await arun(task, model, config, **overrides)
        out[result.model] = result
    return out
