"""Turning a RunResult into something a human or a CI job can read.

No templating engine, no rich dependency. Four output shapes: a terminal
summary, markdown for a PR comment, a JSON blob for storage, and JSONL for
when you want to grep individual samples.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .types import RunResult, SampleResult

__all__ = [
    "compare_table",
    "to_console",
    "to_json",
    "to_markdown",
    "write_json",
    "write_jsonl",
]


def _bar(fraction: float, width: int = 20) -> str:
    filled = round(max(0.0, min(1.0, fraction)) * width)
    return "#" * filled + "." * (width - filled)


def _truncate(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def to_console(result: RunResult, *, failures: int = 5, width: int = 20) -> str:
    """A short summary for a terminal."""
    lines = [
        f"{result.task} @ {result.model}",
        f"  {_bar(result.accuracy, width)}  accuracy {result.accuracy:.1%} "
        f"({sum(1 for r in result if r.passed)}/{len(result)})",
    ]
    if abs(result.mean_score - result.accuracy) > 1e-9:
        lines.append(
            f"  {_bar(result.mean_score, width)}  mean score {result.mean_score:.3f}"
        )

    per_validator = result.by_validator()
    if len(per_validator) > 1:
        lines.append("  by validator:")
        pad = max(len(k) for k in per_validator)
        for name, value in sorted(per_validator.items(), key=lambda kv: kv[1]):
            lines.append(f"    {name:<{pad}}  {value:.3f}")

    usage = result.usage
    if usage.total_tokens:
        lines.append(
            f"  tokens: {usage.input_tokens:,} in / {usage.output_tokens:,} out"
        )
    if result.cache_hits:
        lines.append(f"  cache: {result.cache_hits}/{len(result)} hits")
    lines.append(f"  took {result.duration_s:.1f}s")

    if result.errors:
        lines.append(f"  errors: {len(result.errors)}")

    failed = [r for r in result if not r.passed]
    if failed and failures:
        lines.append(f"  failures (showing {min(failures, len(failed))} of {len(failed)}):")
        for r in failed[:failures]:
            lines.append(f"    {r.sample.id}: {_truncate(_why(r), 100)}")
    return "\n".join(lines)


def _why(result: SampleResult) -> str:
    """One line explaining why a sample didn't pass."""
    if result.error:
        return result.error
    reasons = [s.reason for s in result.scores if not s.passed and s.reason]
    if reasons:
        return "; ".join(reasons)
    failed = [s.name for s in result.scores if not s.passed]
    return f"failed {', '.join(failed)}" if failed else "no scores"


def to_markdown(
    result: RunResult,
    *,
    failures: int = 10,
    include_completions: bool = False,
) -> str:
    """Markdown suitable for pasting into a PR or an issue."""
    passed = sum(1 for r in result if r.passed)
    lines = [
        f"## {result.task} - `{result.model}`",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| accuracy | **{result.accuracy:.1%}** ({passed}/{len(result)}) |",
        f"| mean score | {result.mean_score:.3f} |",
        f"| errors | {len(result.errors)} |",
        f"| tokens | {result.usage.total_tokens:,} |",
        f"| duration | {result.duration_s:.1f}s |",
    ]

    per_validator = result.by_validator()
    if len(per_validator) > 1:
        lines += ["", "| validator | mean |", "| --- | --- |"]
        lines += [
            f"| `{name}` | {value:.3f} |"
            for name, value in sorted(per_validator.items(), key=lambda kv: kv[1])
        ]

    failed = [r for r in result if not r.passed]
    if failed and failures:
        lines += [
            "",
            f"### Failures ({len(failed)})",
            "",
            "| sample | why |",
            "| --- | --- |",
        ]
        for r in failed[:failures]:
            why = _truncate(_why(r), 160).replace("|", "\\|")
            lines.append(f"| `{r.sample.id}` | {why} |")
        if len(failed) > failures:
            lines.append(f"| ... | _{len(failed) - failures} more_ |")

        if include_completions:
            lines += ["", "<details><summary>Completions</summary>", ""]
            for r in failed[:failures]:
                text = r.completion.text if r.completion else "(no completion)"
                lines += [f"**`{r.sample.id}`**", "", "```", _truncate(text, 1000), "```", ""]
            lines.append("</details>")

    return "\n".join(lines)


def to_json(result: RunResult, *, include_samples: bool = True, indent: int = 2) -> str:
    """Serialise a run. ``default=str`` so odd target types don't blow up."""
    return json.dumps(
        result.to_dict(include_samples=include_samples),
        indent=indent,
        default=str,
        ensure_ascii=False,
    )


def write_json(
    result: RunResult, path: str | Path, *, include_samples: bool = True
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(to_json(result, include_samples=include_samples), encoding="utf-8")
    return path


def write_jsonl(result: RunResult, path: str | Path) -> Path:
    """One line per sample. Easier to diff between runs than a nested blob."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in result:
            record: dict[str, Any] = {
                "task": result.task,
                "model": result.model,
                "sample_id": r.sample.id,
                "passed": r.passed,
                "value": r.value,
                "error": r.error,
                "scores": {s.name: s.value for s in r.scores},
                "reasons": {s.name: s.reason for s in r.scores if s.reason},
                "completion": r.completion.text if r.completion else None,
            }
            fh.write(json.dumps(record, default=str, ensure_ascii=False) + "\n")
    return path


def compare_table(
    results: Mapping[str, RunResult] | Sequence[RunResult],
    *,
    markdown: bool = False,
) -> str:
    """Side-by-side accuracy for several models on the same task."""
    runs = list(results.values()) if isinstance(results, Mapping) else list(results)
    if not runs:
        return "(no results)"

    rows = [
        (
            run.model,
            f"{run.accuracy:.1%}",
            f"{run.mean_score:.3f}",
            str(len(run.errors)),
            f"{run.usage.total_tokens:,}",
            f"{run.duration_s:.1f}s",
        )
        for run in sorted(runs, key=lambda r: r.accuracy, reverse=True)
    ]
    headers = ("model", "accuracy", "mean", "errors", "tokens", "time")

    if markdown:
        lines = [
            f"### {runs[0].task}",
            "",
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
        ]
        lines += ["| " + " | ".join(row) + " |" for row in rows]
        return "\n".join(lines)

    widths = [
        max(len(headers[i]), max(len(row[i]) for row in rows))
        for i in range(len(headers))
    ]
    out = ["  ".join(h.ljust(w) for h, w in zip(headers, widths, strict=True))]
    out.append("  ".join("-" * w for w in widths))
    out += [
        "  ".join(cell.ljust(w) for cell, w in zip(row, widths, strict=True))
        for row in rows
    ]
    return "\n".join(out)
