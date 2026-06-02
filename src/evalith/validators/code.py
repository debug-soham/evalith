"""Validators that execute the model's code in a sandbox.

The usual shape of a coding eval:

    Task(
        name="humaneval-ish",
        samples=load_jsonl("problems.jsonl"),
        validators=[code_passes_tests()],   # reads sample.metadata["cases"]
    )

Nothing here ever runs code in the harness process.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ..errors import ConfigError
from ..sandbox import ExecResult, Sandbox, SandboxPolicy, default_sandbox
from ..types import Completion, Sample, Score
from .base import ValidatorFn

__all__ = [
    "extract_code",
    "code_runs",
    "code_passes_tests",
    "produces_output",
]

_FENCE = re.compile(
    r"```[ \t]*(?P<lang>[\w+-]*)[ \t]*\r?\n(?P<body>.*?)```",
    re.DOTALL,
)

# Harness results go to stderr behind a sentinel so they can't be confused
# with anything the solution itself printed.
_SENTINEL = "@@EVALITH_CASES@@"

_CASE_HARNESS = """

# --- evalith test harness (appended, not written by the model) ---
def __evalith_report():
    import json as _json, sys as _sys
    _out = []
    for _i, _src in enumerate(__EVALITH_CASES__):
        try:
            exec(compile(_src, "<case %d>" % _i, "exec"), globals())
        except BaseException as _exc:
            _out.append({"i": _i, "ok": False,
                         "error": "%s: %s" % (type(_exc).__name__, _exc)})
        else:
            _out.append({"i": _i, "ok": True, "error": ""})
    _sys.stderr.write("\\n" + __SENTINEL__ + _json.dumps(_out) + "\\n")
    _sys.stderr.flush()
    return _out

__evalith_report()
"""


def extract_code(
    text: str,
    *,
    lang: str = "python",
    pick: str = "longest",
) -> str:
    """Pull source out of a chat reply.

    Models wrap code in fences, sometimes after a paragraph of preamble and
    sometimes alongside a second block showing example usage. ``pick`` says
    what to do when there are several: ``"longest"`` (default, usually the
    real solution), ``"first"``, ``"last"`` or ``"all"`` to concatenate.
    """
    blocks = [
        (m.group("lang").lower(), m.group("body"))
        for m in _FENCE.finditer(text)
    ]
    if not blocks:
        # No fences at all: assume the whole reply is code. This is right
        # more often than it sounds, if the prompt asked for code only.
        return text.strip()

    wanted = lang.lower()
    aliases = {"python": {"python", "py", "python3", ""}}.get(wanted, {wanted, ""})
    matching = [body for tag, body in blocks if tag in aliases]
    if not matching:
        matching = [body for _, body in blocks]

    if pick == "first":
        chosen = matching[0]
    elif pick == "last":
        chosen = matching[-1]
    elif pick == "all":
        # strip each block first, or the fences' own trailing newlines stack up
        chosen = "\n\n".join(b.strip() for b in matching)
    elif pick == "longest":
        chosen = max(matching, key=len)
    else:
        raise ConfigError(f"pick must be first/last/longest/all, got {pick!r}")
    return chosen.strip()


def _parse_cases(result: ExecResult) -> list[dict[str, Any]] | None:
    """Find the harness report in stderr, if the program got that far."""
    for line in reversed(result.stderr.splitlines()):
        if line.startswith(_SENTINEL):
            try:
                return json.loads(line[len(_SENTINEL) :])
            except json.JSONDecodeError:
                return None
    return None


def _strip_sentinel(result: ExecResult) -> str:
    return "\n".join(
        ln for ln in result.stderr.splitlines() if not ln.startswith(_SENTINEL)
    ).strip()


def _resolve_cases(sample: Sample, cases: Any, key: str) -> list[str]:
    if cases is None:
        found = sample.metadata.get(key, sample.target)
    elif callable(cases):
        found = cases(sample)
    else:
        found = cases
    if found is None:
        raise ConfigError(
            f"sample {sample.id}: no test cases; set metadata[{key!r}], "
            "the sample target, or pass cases= to the validator"
        )
    if isinstance(found, str):
        return [found]
    if isinstance(found, Sequence):
        return [str(c) for c in found]
    raise ConfigError(f"sample {sample.id}: cases must be a string or a list")


def code_runs(
    *,
    name: str = "code_runs",
    setup: str = "",
    sandbox: Sandbox | None = None,
    policy: SandboxPolicy | None = None,
    lang: str = "python",
    pick: str = "longest",
) -> ValidatorFn:
    """Passes if the extracted code executes without raising."""

    async def check(sample: Sample, completion: Completion) -> Score:
        code = extract_code(completion.text, lang=lang, pick=pick)
        if not code.strip():
            return Score(name, 0.0, False, "no code in completion")
        box = sandbox or default_sandbox()
        result = await box.run(setup + code, policy=policy)
        return Score(
            name,
            1.0 if result.ok else 0.0,
            result.ok,
            "" if result.ok else result.summary(),
            {"exec": result.to_dict()},
        )

    check.name = name  # type: ignore[attr-defined]
    return check


def code_passes_tests(
    cases: str | Sequence[str] | Callable[[Sample], Sequence[str]] | None = None,
    *,
    name: str = "code_passes_tests",
    setup: str = "",
    cases_key: str = "cases",
    partial: bool = True,
    files: Mapping[str, str] | None = None,
    sandbox: Sandbox | None = None,
    policy: SandboxPolicy | None = None,
    lang: str = "python",
    pick: str = "longest",
) -> ValidatorFn:
    """Run the model's code, then run test cases against it.

    Each case is a snippet (usually an ``assert``) executed in the same
    namespace as the solution but caught independently, so one failure does
    not hide the others. With ``partial=True`` the score is the fraction of
    cases that passed; with ``partial=False`` it's all or nothing.

    Cases come from the ``cases`` argument, else ``sample.metadata["cases"]``,
    else ``sample.target``.
    """

    async def check(sample: Sample, completion: Completion) -> Score:
        code = extract_code(completion.text, lang=lang, pick=pick)
        if not code.strip():
            return Score(name, 0.0, False, "no code in completion")

        case_list = _resolve_cases(sample, cases, cases_key)
        program = (
            setup
            + code
            + "\n\n__EVALITH_CASES__ = "
            + repr(list(case_list))
            + "\n"
            # replace, not .format: the harness is full of dict literals
            + _CASE_HARNESS.replace("__SENTINEL__", repr(_SENTINEL))
        )

        box = sandbox or default_sandbox()
        result = await box.run(program, files=files, policy=policy)
        report = _parse_cases(result)

        if report is None:
            # The program died before the harness ran: a syntax error, an
            # import that doesn't exist, a timeout, or code at module level
            # that raised. All of those are a zero, but say which.
            reason = "timed out" if result.timed_out else result.summary()
            return Score(
                name,
                0.0,
                False,
                f"code did not run to completion ({reason})",
                {"exec": result.to_dict(), "cases_total": len(case_list)},
            )

        passed = [r for r in report if r["ok"]]
        failed = [r for r in report if not r["ok"]]
        fraction = len(passed) / len(report) if report else 0.0
        value = fraction if partial else (1.0 if not failed else 0.0)
        ok = not failed

        if ok:
            reason = ""
        else:
            first = failed[0]
            extra = f" (+{len(failed) - 1} more)" if len(failed) > 1 else ""
            reason = (
                f"{len(failed)}/{len(report)} cases failed: "
                f"{case_list[first['i']].strip()[:120]} -> {first['error']}{extra}"
            )

        return Score(
            name,
            value,
            ok,
            reason,
            {
                "cases_passed": len(passed),
                "cases_total": len(report),
                "failures": failed[:10],
                "stdout": result.stdout[:2000],
                "stderr": _strip_sentinel(result)[:2000],
            },
        )

    check.name = name  # type: ignore[attr-defined]
    return check


def produces_output(
    expected: str | Callable[[Sample], str] | None = None,
    *,
    name: str = "produces_output",
    strip: bool = True,
    setup: str = "",
    stdin: str = "",
    sandbox: Sandbox | None = None,
    policy: SandboxPolicy | None = None,
    lang: str = "python",
    pick: str = "longest",
) -> ValidatorFn:
    """Run the code and compare its stdout to the expected text.

    For problems phrased as "read stdin, print the answer". Defaults to
    comparing against ``sample.target``.
    """

    async def check(sample: Sample, completion: Completion) -> Score:
        code = extract_code(completion.text, lang=lang, pick=pick)
        if not code.strip():
            return Score(name, 0.0, False, "no code in completion")

        if expected is None:
            want = sample.target
        elif callable(expected):
            want = expected(sample)
        else:
            want = expected
        if want is None:
            raise ConfigError(f"sample {sample.id}: nothing to compare stdout against")
        want = str(want)

        box = sandbox or default_sandbox()
        result = await box.run(setup + code, stdin=stdin, policy=policy)
        if not result.ok:
            return Score(
                name,
                0.0,
                False,
                f"code failed before producing output ({result.summary()})",
                {"exec": result.to_dict()},
            )

        got = result.stdout
        if strip:
            got, want = got.strip(), want.strip()
        ok = got == want
        return Score(
            name,
            1.0 if ok else 0.0,
            ok,
            "" if ok else f"stdout {got[:200]!r} != expected {want[:200]!r}",
            {"stdout": result.stdout[:2000]},
        )

    check.name = name  # type: ignore[attr-defined]
    return check
