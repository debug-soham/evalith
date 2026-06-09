"""Text validators: the boring 80% of grading.

Every factory here returns a named callable, so you can stack several in one
task and still tell the scores apart in the report.
"""

from __future__ import annotations

import re
import string
import unicodedata
from collections.abc import Callable, Sequence

from ..errors import ConfigError
from ..types import Completion, Sample, Score
from .base import ValidatorFn

__all__ = [
    "contains",
    "exact_match",
    "length_between",
    "normalize",
    "not_contains",
    "numeric_close",
    "one_of",
    "regex_match",
]

_PUNCT = str.maketrans("", "", string.punctuation)
_ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize(
    text: str,
    *,
    case: bool = False,
    punctuation: bool = False,
    articles: bool = False,
    whitespace: bool = True,
) -> str:
    """Squash the differences nobody means to test for.

    Defaults only collapse whitespace; everything else is opt in, because
    "is the model allowed to say 'The Paris'" is a question about your eval,
    not something a library should decide.
    """
    text = unicodedata.normalize("NFKC", text)
    if not case:
        text = text.lower()
    if punctuation:
        text = text.translate(_PUNCT)
    if articles:
        text = _ARTICLES.sub(" ", text)
    if whitespace:
        text = " ".join(text.split())
    return text.strip()


def _target_strings(sample: Sample) -> list[str]:
    target = sample.target
    if target is None:
        raise ConfigError(f"sample {sample.id} has no target to compare against")
    if isinstance(target, str):
        return [target]
    if isinstance(target, Sequence):
        return [str(t) for t in target]
    return [str(target)]


def exact_match(
    *,
    name: str = "exact_match",
    case_sensitive: bool = False,
    strip_punctuation: bool = False,
    ignore_articles: bool = False,
    extract: Callable[[str], str] | None = None,
) -> ValidatorFn:
    """Completion must equal the target (after normalisation).

    If ``sample.target`` is a list, matching any entry counts.
    """
    opts = {
        "case": case_sensitive,
        "punctuation": strip_punctuation,
        "articles": ignore_articles,
    }

    def check(sample: Sample, completion: Completion) -> Score:
        got = extract(completion.text) if extract else completion.text
        got_norm = normalize(got, **opts)
        wanted = [normalize(t, **opts) for t in _target_strings(sample)]
        ok = got_norm in wanted
        return Score(
            name,
            1.0 if ok else 0.0,
            ok,
            "" if ok else f"expected one of {wanted!r}, got {got_norm!r}",
            {"got": got_norm, "expected": wanted},
        )

    check.name = name  # type: ignore[attr-defined]
    return check


def contains(
    needle: str | Sequence[str] | None = None,
    *,
    name: str = "contains",
    case_sensitive: bool = False,
    require: str = "any",
) -> ValidatorFn:
    """Completion must contain the needle(s), or the sample's target.

    ``require="all"`` demands every needle; ``"any"`` is the default.
    """
    if require not in ("any", "all"):
        raise ConfigError("require must be 'any' or 'all'")

    def check(sample: Sample, completion: Completion) -> Score:
        if needle is None:
            wanted = _target_strings(sample)
        elif isinstance(needle, str):
            wanted = [needle]
        else:
            wanted = list(needle)

        hay = completion.text if case_sensitive else completion.text.lower()
        found = [
            w for w in wanted if (w if case_sensitive else w.lower()) in hay
        ]
        ok = bool(found) if require == "any" else len(found) == len(wanted)
        missing = [w for w in wanted if w not in found]
        return Score(
            name,
            1.0 if ok else 0.0,
            ok,
            "" if ok else f"missing {missing!r}",
            {"found": found, "missing": missing},
        )

    check.name = name  # type: ignore[attr-defined]
    return check


def not_contains(
    needles: str | Sequence[str],
    *,
    name: str = "not_contains",
    case_sensitive: bool = False,
) -> ValidatorFn:
    """Completion must not contain any of these. Refusal and leak checks."""
    wanted = [needles] if isinstance(needles, str) else list(needles)

    def check(sample: Sample, completion: Completion) -> Score:
        hay = completion.text if case_sensitive else completion.text.lower()
        hits = [w for w in wanted if (w if case_sensitive else w.lower()) in hay]
        ok = not hits
        return Score(
            name,
            1.0 if ok else 0.0,
            ok,
            "" if ok else f"found forbidden {hits!r}",
            {"hits": hits},
        )

    check.name = name  # type: ignore[attr-defined]
    return check


def regex_match(
    pattern: str | re.Pattern[str],
    *,
    name: str = "regex_match",
    group: int | str | None = None,
    flags: int = 0,
    full: bool = False,
) -> ValidatorFn:
    """Completion must match ``pattern``.

    With ``group``, the captured group is compared to the sample target
    instead - which is how you grade "the answer is 42" style outputs.
    """
    rx = re.compile(pattern, flags) if isinstance(pattern, str) else pattern

    def check(sample: Sample, completion: Completion) -> Score:
        m = rx.fullmatch(completion.text) if full else rx.search(completion.text)
        if m is None:
            return Score(name, 0.0, False, f"no match for {rx.pattern!r}")
        if group is None:
            return Score(name, 1.0, True, "", {"match": m.group(0)})
        captured = m.group(group)
        wanted = [normalize(t) for t in _target_strings(sample)]
        got = normalize(captured or "")
        ok = got in wanted
        return Score(
            name,
            1.0 if ok else 0.0,
            ok,
            "" if ok else f"captured {got!r}, expected one of {wanted!r}",
            {"captured": got, "expected": wanted},
        )

    check.name = name  # type: ignore[attr-defined]
    return check


_NUMBER = re.compile(r"-?\d[\d,]*\.?\d*(?:[eE][-+]?\d+)?")


def numeric_close(
    *,
    name: str = "numeric_close",
    rel_tol: float = 0.0,
    abs_tol: float = 0.0,
    pick: str = "last",
) -> ValidatorFn:
    """Pull a number out of the completion and compare it to the target.

    ``pick="last"`` because models like to show their working and then state
    the answer. Use ``"first"`` if your prompt says answer-first.
    """
    if pick not in ("first", "last"):
        raise ConfigError("pick must be 'first' or 'last'")

    def check(sample: Sample, completion: Completion) -> Score:
        try:
            expected = float(sample.target)
        except (TypeError, ValueError) as exc:
            raise ConfigError(
                f"sample {sample.id}: target {sample.target!r} is not numeric"
            ) from exc

        found = _NUMBER.findall(completion.text)
        if not found:
            return Score(name, 0.0, False, "no number in completion")
        raw = found[0] if pick == "first" else found[-1]
        try:
            got = float(raw.replace(",", ""))
        except ValueError:
            return Score(name, 0.0, False, f"could not parse {raw!r}")

        tol = max(abs_tol, rel_tol * abs(expected))
        delta = abs(got - expected)
        ok = delta <= tol
        return Score(
            name,
            1.0 if ok else 0.0,
            ok,
            "" if ok else f"expected {expected}, got {got} (delta {delta:g})",
            {"got": got, "expected": expected, "delta": delta},
        )

    check.name = name  # type: ignore[attr-defined]
    return check


def _choice_pattern(choice: str, case_sensitive: bool) -> re.Pattern[str]:
    """Match a choice as a whole word where that makes sense.

    Without this, ``one_of(["A", "B"])`` sees the "A" inside "answer" and
    reports the completion as ambiguous. Boundaries are only added on sides
    that actually start or end with a word character, so a choice like "C++"
    or "(a)" still matches.
    """
    body = re.escape(choice)
    if choice[:1].isalnum() or choice[:1] == "_":
        body = r"\b" + body
    if choice[-1:].isalnum() or choice[-1:] == "_":
        body = body + r"\b"
    return re.compile(body, 0 if case_sensitive else re.IGNORECASE)


def one_of(
    choices: Sequence[str],
    *,
    name: str = "one_of",
    case_sensitive: bool = False,
) -> ValidatorFn:
    """Completion must resolve to one of ``choices`` and match the target.

    For multiple choice. Tolerates the model wrapping its answer in prose, as
    long as exactly one choice appears as a whole word.
    """
    if not choices:
        raise ConfigError("one_of needs at least one choice")
    patterns = [(c, _choice_pattern(c, case_sensitive)) for c in choices]

    def check(sample: Sample, completion: Completion) -> Score:
        text = completion.text
        present = [c for c, rx in patterns if rx.search(text)]
        if len(present) != 1:
            return Score(
                name,
                0.0,
                False,
                f"expected exactly one of {list(choices)!r}, found {present!r}",
                {"found": present},
            )
        picked = present[0]
        wanted = _target_strings(sample)
        ok = any(
            picked == w if case_sensitive else picked.lower() == w.lower()
            for w in wanted
        )
        return Score(
            name,
            1.0 if ok else 0.0,
            ok,
            "" if ok else f"picked {picked!r}, expected {wanted!r}",
            {"picked": picked, "expected": wanted},
        )

    check.name = name  # type: ignore[attr-defined]
    return check


def length_between(
    min_chars: int = 0,
    max_chars: int | None = None,
    *,
    name: str = "length_between",
    unit: str = "chars",
) -> ValidatorFn:
    """Guard against empty answers and runaway essays."""
    if unit not in ("chars", "words"):
        raise ConfigError("unit must be 'chars' or 'words'")

    def check(sample: Sample, completion: Completion) -> Score:
        n = len(completion.text) if unit == "chars" else len(completion.text.split())
        ok = n >= min_chars and (max_chars is None or n <= max_chars)
        bound = f">={min_chars}" + (f" and <={max_chars}" if max_chars else "")
        return Score(
            name,
            1.0 if ok else 0.0,
            ok,
            "" if ok else f"{n} {unit}, wanted {bound}",
            {"length": n, "unit": unit},
        )

    check.name = name  # type: ignore[attr-defined]
    return check
