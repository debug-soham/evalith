import json

import pytest

from evalith import Sample, Task, run
from evalith.cli import main
from evalith.errors import EvalithError
from evalith.models.mock import EchoModel, ScriptedModel
from evalith.report import (
    compare_table,
    to_console,
    to_json,
    to_markdown,
    write_json,
    write_jsonl,
)
from evalith.validators import exact_match, length_between

TASK_FILE = """
from evalith import Sample, Task
from evalith.validators import exact_match

task = Task(
    name="tiny",
    samples=[
        Sample(id="a", input="alpha", target="alpha"),
        Sample(id="b", input="beta", target="NOPE"),
    ],
    validators=[exact_match()],
)
"""


@pytest.fixture
def result():
    task = Task(
        name="caps",
        samples=[
            Sample(id="fr", input="France", target="Paris"),
            Sample(id="jp", input="Japan", target="Tokyo"),
        ],
        validators=[exact_match(), length_between(1, 50)],
    )
    return run(task, ScriptedModel(["Paris", "Kyoto"]))


def test_to_console_shows_accuracy_and_failures(result):
    text = to_console(result)
    assert "caps" in text
    assert "50.0%" in text
    assert "jp" in text
    assert "kyoto" in text


def test_to_console_lists_each_validator(result):
    text = to_console(result)
    assert "exact_match" in text and "length_between" in text


def test_to_console_can_hide_failures(result):
    assert "failures" not in to_console(result, failures=0)


def test_to_markdown_is_a_table(result):
    md = to_markdown(result)
    assert md.startswith("## caps")
    assert "| accuracy | **50.0%** (1/2) |" in md
    assert "### Failures (1)" in md


def test_to_markdown_escapes_pipes():
    task = Task(
        name="t",
        samples=[Sample(id="x", input="q", target="a|b")],
        validators=[exact_match()],
    )
    md = to_markdown(run(task, ScriptedModel(["wrong"])))
    assert "\\|" in md


def test_to_markdown_can_include_completions(result):
    md = to_markdown(result, include_completions=True)
    assert "<details>" in md and "Kyoto" in md


def test_to_json_roundtrips(result):
    payload = json.loads(to_json(result))
    assert payload["task"] == "caps"
    assert payload["accuracy"] == 0.5
    assert len(payload["results"]) == 2


def test_to_json_can_omit_samples(result):
    assert "results" not in json.loads(to_json(result, include_samples=False))


def test_to_json_survives_odd_targets():
    task = Task(
        name="t",
        samples=[Sample(input="q", target=object())],
        validators=[length_between(0)],
    )
    assert json.loads(to_json(run(task, EchoModel())))["n"] == 1


def test_write_json_creates_parent_dirs(tmp_path, result):
    path = write_json(result, tmp_path / "nested" / "out.json")
    assert json.loads(path.read_text(encoding="utf-8"))["task"] == "caps"


def test_write_jsonl_is_one_line_per_sample(tmp_path, result):
    path = write_jsonl(result, tmp_path / "out.jsonl")
    lines = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines()]
    assert [ln["sample_id"] for ln in lines] == ["fr", "jp"]
    assert lines[0]["passed"] is True and lines[1]["passed"] is False
    assert lines[1]["scores"]["exact_match"] == 0.0


def test_compare_table_sorts_by_accuracy():
    task = Task(
        name="t",
        samples=[Sample(id="a", input="x", target="x"), Sample(id="b", input="y", target="y")],
        validators=[exact_match()],
    )
    results = {
        "weak": run(task, ScriptedModel(["x", "nope"], name="weak")),
        "strong": run(task, ScriptedModel(["x", "y"], name="strong")),
    }
    table = compare_table(results)
    assert table.index("strong") < table.index("weak")
    assert "100.0%" in table and "50.0%" in table


def test_compare_table_markdown():
    task = Task(name="t", samples=[Sample(input="x", target="x")], validators=[exact_match()])
    md = compare_table([run(task, EchoModel(name="m"))], markdown=True)
    lines = md.splitlines()
    assert lines[0] == "### t"
    assert lines[2] == "| model | accuracy | mean | errors | tokens | time |"
    assert lines[4].startswith("| m | 100.0% |")


def test_compare_table_with_nothing():
    assert compare_table([]) == "(no results)"


# --- CLI -------------------------------------------------------------------


@pytest.fixture
def task_file(tmp_path):
    path = tmp_path / "tiny_task.py"
    path.write_text(TASK_FILE, encoding="utf-8")
    return path


def test_cli_run(task_file, capsys):
    code = main(["run", str(task_file), "-m", "mock:echo", "-q"])
    out = capsys.readouterr().out
    assert code == 0
    assert "tiny" in out
    assert "50.0%" in out


def test_cli_run_json_format(task_file, capsys):
    main(["run", str(task_file), "-m", "mock:echo", "-q", "--format", "json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["n"] == 2


def test_cli_run_writes_files(task_file, tmp_path, capsys):
    out_json = tmp_path / "r.json"
    out_jsonl = tmp_path / "r.jsonl"
    main(
        [
            "run", str(task_file), "-m", "mock:echo", "-q",
            "--json", str(out_json), "--jsonl", str(out_jsonl),
        ]
    )
    assert json.loads(out_json.read_text(encoding="utf-8"))["task"] == "tiny"
    assert len(out_jsonl.read_text(encoding="utf-8").strip().splitlines()) == 2


def test_cli_min_accuracy_gate(task_file, capsys):
    assert main(["run", str(task_file), "-m", "mock:echo", "-q", "--min-accuracy", "0.9"]) == 1
    assert "below threshold" in capsys.readouterr().err


def test_cli_limit(task_file, capsys):
    main(["run", str(task_file), "-m", "mock:echo", "-q", "-n", "1", "--format", "json"])
    assert json.loads(capsys.readouterr().out)["n"] == 1


def test_cli_markdown(task_file, capsys):
    main(["run", str(task_file), "-m", "mock:echo", "-q", "--markdown"])
    assert capsys.readouterr().out.startswith("## tiny")


def test_cli_rejects_a_missing_file(capsys):
    assert main(["run", "nope.py", "-m", "mock:echo"]) == 2
    assert "no such file" in capsys.readouterr().err


def test_cli_rejects_a_non_python_task(tmp_path, capsys):
    path = tmp_path / "data.jsonl"
    path.write_text("{}", encoding="utf-8")
    assert main(["run", str(path), "-m", "mock:echo"]) == 2
    assert "not a .py file" in capsys.readouterr().err


def test_cli_rejects_a_file_with_no_task(tmp_path, capsys):
    path = tmp_path / "empty_task.py"
    path.write_text("x = 1\n", encoding="utf-8")
    assert main(["run", str(path), "-m", "mock:echo"]) == 2
    assert "defines no task" in capsys.readouterr().err


def test_cli_accepts_a_build_task_factory(tmp_path, capsys):
    path = tmp_path / "factory_task.py"
    path.write_text(
        TASK_FILE.replace("task = Task(", "def build_task():\n    return Task("),
        encoding="utf-8",
    )
    assert main(["run", str(path), "-m", "mock:echo", "-q"]) == 0


def test_cli_index_and_scan(tmp_path, task_file, capsys):
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text('{"text": "alpha beta gamma delta epsilon zeta"}\n', encoding="utf-8")
    idx = tmp_path / "corpus.idx"

    assert main(["index", str(corpus), "-o", str(idx), "--key", "text", "-n", "3"]) == 0
    assert idx.exists()

    assert main(["scan", str(task_file), "--index", str(idx), "-n", "3"]) == 0
    assert "contamination scan" in capsys.readouterr().out


def test_cli_scan_json_output(tmp_path, task_file, capsys):
    assert main(["scan", str(task_file), "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["task"] == "tiny"


def test_cli_scan_fail_on_flag(tmp_path, capsys):
    from evalith.contamination import BIGBENCH_CANARY

    path = tmp_path / "canary_task.py"
    path.write_text(
        "from evalith import Sample, Task\n"
        "from evalith.validators import exact_match\n"
        f"task = Task(name='c', samples=[Sample(input='q {BIGBENCH_CANARY}', target='x')],"
        " validators=[exact_match()])\n",
        encoding="utf-8",
    )
    assert main(["scan", str(path), "--fail-on-flag"]) == 1
