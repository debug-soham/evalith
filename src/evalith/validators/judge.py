"""Model-graded validators.

For the things a regex cannot check: is this summary faithful, is this
explanation actually correct, is the tone right. A second model reads the
answer against a rubric and returns a verdict.

Use this last, not first. A judge is another model with its own failure
modes, it costs a call per sample, and it is the least reproducible thing
in your eval. If `exact_match` or a schema check can answer the question,
use that instead.

Two caveats worth knowing before you trust the numbers:

* Judging a model with itself inflates scores. Use a different model, and
  say which one in your writeup.
* Judges are swayed by length and confidence. A long, assured, wrong answer
  beats a short correct one more often than it should.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from ..errors import ConfigError
from ..models.base import Model, resolve_model
from ..types import Completion, Message, Sample, Score
from .base import ValidatorFn

__all__ = ["llm_judge", "BINARY_TEMPLATE", "GRADED_TEMPLATE"]

BINARY_TEMPLATE = """\
You are grading one answer against a rubric. Be strict and literal.

Rubric:
{rubric}

Question:
{input}
{reference}
Answer to grade:
{output}

Reply with one line of reasoning, then a final line exactly of the form:
VERDICT: PASS
or
VERDICT: FAIL"""

GRADED_TEMPLATE = """\
You are grading one answer against a rubric.

Rubric:
{rubric}

Question:
{input}
{reference}
Answer to grade:
{output}

Reply with one line of reasoning, then a final line exactly of the form:
SCORE: N
where N is an integer from {low} to {high} ({low} = worst, {high} = best)."""

_VERDICT = re.compile(r"VERDICT:\s*(PASS|FAIL)\b", re.IGNORECASE)
_SCORE = re.compile(r"SCORE:\s*(-?\d+(?:\.\d+)?)", re.IGNORECASE)


def _render_input(sample: Sample) -> str:
    if isinstance(sample.input, str):
        return sample.input
    return "\n".join(f"{m.role}: {m.content}" for m in sample.input)


def _render_reference(sample: Sample) -> str:
    if sample.target is None:
        return ""
    return f"\nReference answer (the expected content):\n{sample.target}\n"


def llm_judge(
    model: str | Model,
    rubric: str,
    *,
    name: str = "llm_judge",
    scale: tuple[int, int] | None = None,
    template: str | None = None,
    system: str | None = None,
    max_tokens: int = 512,
    temperature: float = 0.0,
    parse: Callable[[str], tuple[float, bool]] | None = None,
    pass_at: float | None = None,
) -> ValidatorFn:
    """Grade the completion with a second model.

    ``scale=None`` (default) asks for a PASS/FAIL verdict. ``scale=(1, 5)``
    asks for an integer score, normalised into [0, 1]; ``pass_at`` then sets
    the threshold for ``passed`` (default: the top of the scale).

    The judge's reasoning lands in ``Score.reason`` either way, so a
    surprising result is one grep away from an explanation.

        llm_judge(
            "anthropic:claude-sonnet-4-20250514",
            "The answer must mention both causes and be under 100 words.",
        )

    A judge that fails to produce a parseable verdict scores 0 and says so
    in the reason rather than raising - one flaky grading call should not
    take down a 500 sample run.
    """
    if not rubric.strip():
        raise ConfigError("llm_judge needs a rubric")
    if scale is not None:
        low, high = scale
        if low >= high:
            raise ConfigError(f"scale must be (low, high) with low < high, got {scale}")

    judge_template = template or (GRADED_TEMPLATE if scale else BINARY_TEMPLATE)
    threshold = pass_at
    resolved: Model | None = None

    def default_parse(text: str) -> tuple[float, bool]:
        if scale is None:
            match = _VERDICT.search(text)
            if match is None:
                raise ValueError("no VERDICT: line in the judge's reply")
            ok = match.group(1).upper() == "PASS"
            return (1.0 if ok else 0.0), ok

        match = _SCORE.search(text)
        if match is None:
            raise ValueError("no SCORE: line in the judge's reply")
        low, high = scale
        raw = float(match.group(1))
        clamped = min(max(raw, low), high)
        value = (clamped - low) / (high - low)
        cut = high if threshold is None else threshold
        return value, raw >= cut

    parser = parse or default_parse

    async def check(sample: Sample, completion: Completion) -> Score:
        nonlocal resolved
        if resolved is None:
            resolved = resolve_model(model)

        prompt = judge_template.format(
            rubric=rubric,
            input=_render_input(sample),
            reference=_render_reference(sample),
            output=completion.text,
            low=scale[0] if scale else 0,
            high=scale[1] if scale else 1,
        )
        messages: list[Message] = []
        if system:
            messages.append(Message("system", system))
        messages.append(Message("user", prompt))

        try:
            verdict = await resolved.generate(
                messages, max_tokens=max_tokens, temperature=temperature
            )
        # The judge is just another flaky API.
        except Exception as exc:  # noqa: BLE001
            return Score(
                name, 0.0, False, f"judge call failed: {type(exc).__name__}: {exc}",
                {"stage": "call"},
            )

        try:
            value, ok = parser(verdict.text)
        except ValueError as exc:
            return Score(
                name, 0.0, False, f"could not read the judge's verdict: {exc}",
                {"stage": "parse", "judge_output": verdict.text[:1000]},
            )

        return Score(
            name,
            value,
            ok,
            _reasoning(verdict.text),
            {
                "stage": "graded",
                "judge_model": verdict.model or getattr(resolved, "name", ""),
                "judge_output": verdict.text[:1000],
                "judge_tokens": verdict.usage.total_tokens,
            },
        )

    check.name = name  # type: ignore[attr-defined]
    return check


def _reasoning(text: str, limit: int = 300) -> str:
    """The judge's explanation, minus the verdict line itself."""
    lines = [
        ln.strip()
        for ln in text.strip().splitlines()
        if ln.strip() and not _VERDICT.search(ln) and not _SCORE.search(ln)
    ]
    joined = " ".join(lines)
    return joined if len(joined) <= limit else joined[: limit - 1] + "…"
