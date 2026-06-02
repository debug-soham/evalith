import pytest

from evalith import Sample, Task, arun
from evalith.errors import ConfigError
from evalith.models.mock import ScriptedModel
from evalith.sandbox import SandboxPolicy
from evalith.types import Completion
from evalith.validators import (
    code_passes_tests,
    code_runs,
    extract_code,
    produces_output,
)

FAST = SandboxPolicy(timeout_s=10.0, memory_mb=256)


async def grade(validator, text, sample):
    return await validator(sample, Completion(text))


def test_extract_code_from_a_fenced_block():
    assert extract_code("Sure!\n```python\nx = 1\n```\nDone.") == "x = 1"


def test_extract_code_without_a_language_tag():
    assert extract_code("```\nx = 1\n```") == "x = 1"


def test_extract_code_prefers_the_longest_block():
    text = "```python\nx=1\n```\nand\n```python\ndef f():\n    return 2\n```"
    assert extract_code(text) == "def f():\n    return 2"


def test_extract_code_can_take_the_first_or_last():
    text = "```python\nfirst = 1\n```\n```python\nsecond = 2\nmore = 3\n```"
    assert extract_code(text, pick="first") == "first = 1"
    assert extract_code(text, pick="last").startswith("second")


def test_extract_code_concatenates_with_all():
    text = "```python\na = 1\n```\n```python\nb = 2\n```"
    assert extract_code(text, pick="all") == "a = 1\n\nb = 2"


def test_extract_code_prefers_the_right_language():
    text = "```sql\nSELECT 1\n```\n```python\nx = 1\n```"
    assert extract_code(text, lang="python") == "x = 1"


def test_extract_code_falls_back_to_the_whole_reply():
    assert extract_code("def f():\n    return 1") == "def f():\n    return 1"


def test_extract_code_rejects_a_bad_pick():
    with pytest.raises(ConfigError):
        extract_code("```\nx\n```", pick="middle")


async def test_code_runs_passes_for_working_code():
    s = await grade(code_runs(policy=FAST), "```python\nx = 1 + 1\n```", Sample(input="q"))
    assert s.passed


async def test_code_runs_fails_for_broken_code():
    s = await grade(code_runs(policy=FAST), "```python\n1/0\n```", Sample(input="q"))
    assert not s.passed
    assert "ZeroDivisionError" in s.reason


async def test_code_runs_with_no_code():
    s = await grade(code_runs(policy=FAST), "", Sample(input="q"))
    assert not s.passed and s.reason == "no code in completion"


async def test_all_cases_passing_scores_one():
    sample = Sample(input="q", metadata={"cases": ["assert f(1) == 2", "assert f(2) == 3"]})
    s = await grade(
        code_passes_tests(policy=FAST),
        "```python\ndef f(x):\n    return x + 1\n```",
        sample,
    )
    assert s.passed and s.value == 1.0
    assert s.details["cases_passed"] == 2


async def test_partial_credit_for_partly_correct_code():
    sample = Sample(
        input="q",
        metadata={"cases": ["assert f(1) == 1", "assert f(-1) == -1", "assert f(0) == 0"]},
    )
    s = await grade(
        code_passes_tests(policy=FAST),
        "```python\ndef f(x):\n    return abs(x)\n```",
        sample,
    )
    assert not s.passed
    assert s.value == pytest.approx(2 / 3)
    assert s.details["cases_passed"] == 2


async def test_partial_can_be_turned_off():
    sample = Sample(input="q", metadata={"cases": ["assert f(1) == 1", "assert f(-1) == -1"]})
    s = await grade(
        code_passes_tests(partial=False, policy=FAST),
        "```python\ndef f(x):\n    return abs(x)\n```",
        sample,
    )
    assert s.value == 0.0


async def test_one_failing_case_does_not_hide_the_others():
    sample = Sample(
        input="q", metadata={"cases": ["assert False", "assert True", "assert True"]}
    )
    s = await grade(code_passes_tests(policy=FAST), "```python\npass\n```", sample)
    assert s.details["cases_total"] == 3
    assert s.details["cases_passed"] == 2


async def test_syntax_error_scores_zero_with_an_explanation():
    sample = Sample(input="q", metadata={"cases": ["assert True"]})
    s = await grade(code_passes_tests(policy=FAST), "```python\ndef f(:\n```", sample)
    assert s.value == 0.0
    assert "did not run to completion" in s.reason
    assert "SyntaxError" in s.reason


async def test_infinite_loop_scores_zero_and_says_so():
    sample = Sample(input="q", metadata={"cases": ["assert True"]})
    s = await grade(
        code_passes_tests(policy=SandboxPolicy(timeout_s=1.5)),
        "```python\nwhile True:\n    pass\n```",
        sample,
    )
    assert s.value == 0.0
    assert "timed out" in s.reason


async def test_solution_stdout_does_not_confuse_the_harness():
    # A solution that prints JSON-looking junk must not break case parsing.
    sample = Sample(input="q", metadata={"cases": ["assert f() == 1"]})
    s = await grade(
        code_passes_tests(policy=FAST),
        '```python\nprint(\'[{"i": 0, "ok": false}]\')\ndef f():\n    return 1\n```',
        sample,
    )
    assert s.passed


async def test_cases_can_come_from_the_validator():
    s = await grade(
        code_passes_tests(["assert f() == 9"], policy=FAST),
        "```python\ndef f():\n    return 9\n```",
        Sample(input="q"),
    )
    assert s.passed


async def test_cases_can_be_computed_per_sample():
    v = code_passes_tests(lambda s: [f"assert f() == {s.metadata['want']}"], policy=FAST)
    s = await grade(v, "```python\ndef f():\n    return 5\n```", Sample(input="q", metadata={"want": 5}))
    assert s.passed


async def test_missing_cases_is_a_config_error():
    with pytest.raises(ConfigError, match="no test cases"):
        await grade(code_passes_tests(policy=FAST), "```python\npass\n```", Sample(input="q"))


async def test_setup_code_is_prepended():
    sample = Sample(input="q", metadata={"cases": ["assert f() == 3"]})
    s = await grade(
        code_passes_tests(setup="import math\n", policy=FAST),
        "```python\ndef f():\n    return int(math.pi)\n```",
        sample,
    )
    assert s.passed


async def test_produces_output_compares_stdout():
    s = await grade(
        produces_output(policy=FAST),
        "```python\nprint(42)\n```",
        Sample(input="q", target="42"),
    )
    assert s.passed


async def test_produces_output_reports_a_mismatch():
    s = await grade(
        produces_output(policy=FAST),
        "```python\nprint(41)\n```",
        Sample(input="q", target="42"),
    )
    assert not s.passed and "!=" in s.reason


async def test_produces_output_with_stdin():
    s = await grade(
        produces_output(stdin="7\n", policy=FAST),
        "```python\nprint(int(input()) * 2)\n```",
        Sample(input="q", target="14"),
    )
    assert s.passed


async def test_produces_output_fails_when_code_crashes():
    s = await grade(
        produces_output(policy=FAST),
        "```python\nraise SystemExit(3)\n```",
        Sample(input="q", target="x"),
    )
    assert not s.passed and "failed before producing output" in s.reason


async def test_full_run_through_the_task_api():
    task = Task(
        name="code",
        samples=[
            Sample(id="good", input="add", metadata={"cases": ["assert add(1, 2) == 3"]}),
            Sample(id="bad", input="add", metadata={"cases": ["assert add(1, 2) == 3"]}),
        ],
        validators=[code_passes_tests(policy=FAST)],
    )
    model = ScriptedModel(
        [
            "```python\ndef add(a, b):\n    return a + b\n```",
            "```python\ndef add(a, b):\n    return a - b\n```",
        ]
    )
    result = await arun(task, model, concurrency=2)
    assert result.accuracy == 0.5
    assert result.results[0].passed and not result.results[1].passed
