"""Validators for structured output.

Grading JSON from a chat model has two separate failure modes and it's worth
scoring them separately: the model emitted something that isn't JSON at all,
or it emitted valid JSON with the wrong shape. These validators report which.

``json_schema`` needs the ``schema`` extra (jsonschema); ``matches_model``
needs pydantic. Both import lazily.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ..errors import ConfigError
from ..types import Completion, Sample, Score
from .base import ValidatorFn

__all__ = [
    "extract_json",
    "is_json",
    "json_schema",
    "matches_model",
    "json_subset",
    "has_keys",
]

_JSON_FENCE = re.compile(r"```[ \t]*(?:json|jsonc)?[ \t]*\r?\n(?P<body>.*?)```", re.DOTALL)

_MISSING = object()


def _balanced_span(text: str, open_ch: str, close_ch: str) -> str | None:
    """Find the first balanced {...} or [...], ignoring braces inside strings."""
    start = text.find(open_ch)
    if start == -1:
        return None
    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def extract_json(text: str) -> Any:
    """Get a JSON value out of a chat reply, or raise ValueError.

    Tries, in order: the whole string, a ```json fenced block, then the first
    balanced object or array found anywhere in the text. That last one is
    what saves you from "Sure! Here's the JSON: {...} Let me know if ...".
    """
    candidates: list[str] = [text.strip()]
    for m in _JSON_FENCE.finditer(text):
        candidates.append(m.group("body").strip())
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        span = _balanced_span(text, open_ch, close_ch)
        if span:
            candidates.append(span)

    last_error = ""
    for candidate in candidates:
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_error = exc.msg
    raise ValueError(last_error or "no JSON found")


def _import(module: str, extra: str):
    import importlib

    try:
        return importlib.import_module(module)
    except ImportError as exc:  # pragma: no cover - depends on install
        raise ConfigError(
            f"{module} is required for this validator; try: uv add 'evalith[{extra}]'"
        ) from exc


def is_json(*, name: str = "is_json", strict: bool = False) -> ValidatorFn:
    """Passes if the completion contains parseable JSON.

    ``strict=True`` means the whole completion must be JSON with no prose
    around it, which is what you want when testing a JSON-mode prompt.
    """

    def check(sample: Sample, completion: Completion) -> Score:
        if strict:
            try:
                json.loads(completion.text.strip())
            except json.JSONDecodeError as exc:
                return Score(name, 0.0, False, f"not valid JSON: {exc.msg}")
            return Score(name, 1.0, True)
        try:
            extract_json(completion.text)
        except ValueError as exc:
            return Score(name, 0.0, False, f"no JSON found: {exc}")
        return Score(name, 1.0, True)

    check.name = name  # type: ignore[attr-defined]
    return check


def json_schema(
    schema: Mapping[str, Any] | Callable[[Sample], Mapping[str, Any]] | None = None,
    *,
    name: str = "json_schema",
    schema_key: str = "schema",
    strict: bool = False,
    max_errors: int = 3,
) -> ValidatorFn:
    """Validate the completion's JSON against a JSON Schema.

    The schema can be fixed, computed per sample, or read from
    ``sample.metadata["schema"]`` so one task can mix shapes.
    """

    def check(sample: Sample, completion: Completion) -> Score:
        jsonschema = _import("jsonschema", "schema")

        if schema is None:
            spec = sample.metadata.get(schema_key)
        elif callable(schema):
            spec = schema(sample)
        else:
            spec = schema
        if spec is None:
            raise ConfigError(
                f"sample {sample.id}: no schema (pass schema= or set "
                f"metadata[{schema_key!r}])"
            )

        try:
            payload = (
                json.loads(completion.text.strip())
                if strict
                else extract_json(completion.text)
            )
        except (ValueError, json.JSONDecodeError) as exc:
            return Score(name, 0.0, False, f"not valid JSON: {exc}", {"stage": "parse"})

        validator_cls = jsonschema.validators.validator_for(spec)
        try:
            validator_cls.check_schema(spec)
        except jsonschema.SchemaError as exc:
            raise ConfigError(f"sample {sample.id}: the schema itself is invalid: {exc.message}") from exc

        errors = sorted(validator_cls(spec).iter_errors(payload), key=lambda e: list(e.path))
        if not errors:
            return Score(name, 1.0, True, "", {"stage": "valid"})

        described = [
            f"{'/'.join(str(p) for p in e.path) or '<root>'}: {e.message}"
            for e in errors[:max_errors]
        ]
        extra = f" (+{len(errors) - max_errors} more)" if len(errors) > max_errors else ""
        return Score(
            name,
            0.0,
            False,
            "; ".join(described) + extra,
            {"stage": "schema", "error_count": len(errors), "errors": described},
        )

    check.name = name  # type: ignore[attr-defined]
    return check


def matches_model(
    model: Any,
    *,
    name: str = "matches_model",
    strict: bool = False,
    max_errors: int = 3,
) -> ValidatorFn:
    """Validate the completion's JSON against a pydantic model."""

    def check(sample: Sample, completion: Completion) -> Score:
        pydantic = _import("pydantic", "schema")

        try:
            payload = (
                json.loads(completion.text.strip())
                if strict
                else extract_json(completion.text)
            )
        except (ValueError, json.JSONDecodeError) as exc:
            return Score(name, 0.0, False, f"not valid JSON: {exc}", {"stage": "parse"})

        try:
            model.model_validate(payload)
        except pydantic.ValidationError as exc:
            errors = exc.errors()
            described = [
                f"{'/'.join(str(p) for p in e['loc']) or '<root>'}: {e['msg']}"
                for e in errors[:max_errors]
            ]
            extra = (
                f" (+{len(errors) - max_errors} more)" if len(errors) > max_errors else ""
            )
            return Score(
                name,
                0.0,
                False,
                "; ".join(described) + extra,
                {"stage": "validate", "error_count": len(errors), "errors": described},
            )
        return Score(name, 1.0, True)

    check.name = name  # type: ignore[attr-defined]
    return check


def _walk(expected: Any, actual: Any, path: str, misses: list[str]) -> tuple[int, int]:
    """Compare expected against actual, counting leaves that matched."""
    if isinstance(expected, Mapping):
        if not isinstance(actual, Mapping):
            misses.append(f"{path or '<root>'}: expected object, got {type(actual).__name__}")
            return 0, max(1, len(expected))
        hit = total = 0
        for key, want in expected.items():
            sub = f"{path}.{key}" if path else key
            got = actual.get(key, _MISSING)
            if got is _MISSING:
                misses.append(f"{sub}: missing")
                total += 1
                continue
            h, t = _walk(want, got, sub, misses)
            hit += h
            total += t
        return hit, total

    if isinstance(expected, list):
        if not isinstance(actual, list):
            misses.append(f"{path or '<root>'}: expected array, got {type(actual).__name__}")
            return 0, max(1, len(expected))
        hit = total = 0
        for i, want in enumerate(expected):
            sub = f"{path}[{i}]"
            if i >= len(actual):
                misses.append(f"{sub}: missing")
                total += 1
                continue
            h, t = _walk(want, actual[i], sub, misses)
            hit += h
            total += t
        return hit, total

    if expected == actual:
        return 1, 1
    misses.append(f"{path or '<root>'}: expected {expected!r}, got {actual!r}")
    return 0, 1


def json_subset(
    expected: Any = None,
    *,
    name: str = "json_subset",
    partial: bool = True,
) -> ValidatorFn:
    """Every key/value in ``expected`` must appear in the completion's JSON.

    Extra keys in the output are fine - this is a subset check, which is
    usually what you want when the model is allowed to add commentary fields.
    Defaults to comparing against ``sample.target``.
    """

    def check(sample: Sample, completion: Completion) -> Score:
        want = sample.target if expected is None else expected
        if want is None:
            raise ConfigError(f"sample {sample.id}: nothing to compare JSON against")
        try:
            payload = extract_json(completion.text)
        except ValueError as exc:
            return Score(name, 0.0, False, f"not valid JSON: {exc}", {"stage": "parse"})

        misses: list[str] = []
        hit, total = _walk(want, payload, "", misses)
        fraction = hit / total if total else 1.0
        ok = not misses
        return Score(
            name,
            fraction if partial else (1.0 if ok else 0.0),
            ok,
            "" if ok else "; ".join(misses[:3]),
            {"matched": hit, "total": total, "misses": misses[:10]},
        )

    check.name = name  # type: ignore[attr-defined]
    return check


def has_keys(
    keys: Sequence[str],
    *,
    name: str = "has_keys",
    partial: bool = True,
) -> ValidatorFn:
    """The JSON object must have these top-level keys. Dotted paths allowed."""
    if not keys:
        raise ConfigError("has_keys needs at least one key")

    def resolve(payload: Any, path: str) -> bool:
        node = payload
        for part in path.split("."):
            if not isinstance(node, Mapping) or part not in node:
                return False
            node = node[part]
        return True

    def check(sample: Sample, completion: Completion) -> Score:
        try:
            payload = extract_json(completion.text)
        except ValueError as exc:
            return Score(name, 0.0, False, f"not valid JSON: {exc}", {"stage": "parse"})
        missing = [k for k in keys if not resolve(payload, k)]
        ok = not missing
        fraction = (len(keys) - len(missing)) / len(keys)
        return Score(
            name,
            fraction if partial else (1.0 if ok else 0.0),
            ok,
            "" if ok else f"missing keys: {missing}",
            {"missing": missing},
        )

    check.name = name  # type: ignore[attr-defined]
    return check
