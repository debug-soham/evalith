import json

import pytest

from evalith import Sample, Task
from evalith.errors import ConfigError
from evalith.task import load_jsonl, samples_from_records
from evalith.types import Message
from evalith.validators import exact_match, validator


def ok(sample, completion):
    return True


ok.name = "ok"


def test_task_requires_validators():
    with pytest.raises(ConfigError, match="no validators"):
        Task(name="t", samples=[Sample(input="x")], validators=[])


def test_task_rejects_duplicate_validator_names():
    with pytest.raises(ConfigError, match="distinct names"):
        Task(name="t", samples=[Sample(input="x")], validators=[exact_match(), exact_match()])


def test_task_allows_renamed_duplicates():
    task = Task(
        name="t",
        samples=[Sample(input="x", target="x")],
        validators=[exact_match(), exact_match(name="exact_strict", case_sensitive=True)],
    )
    assert len(task.validators) == 2


def test_task_rejects_duplicate_sample_ids():
    task = Task(
        name="t",
        samples=[Sample(input="a", id="dup"), Sample(input="b", id="dup")],
        validators=[ok],
    )
    with pytest.raises(ConfigError, match="duplicate sample ids"):
        task.load()


def test_task_rejects_empty_dataset():
    with pytest.raises(ConfigError, match="zero samples"):
        Task(name="t", samples=[], validators=[ok]).load()


def test_render_with_string_template():
    task = Task(
        name="t",
        samples=[Sample(input="France", target="Paris")],
        validators=[ok],
        prompt="Capital of {input}?",
        system="be terse",
    )
    turns = task.render(task.load()[0])
    assert [(m.role, m.content) for m in turns] == [
        ("system", "be terse"),
        ("user", "Capital of France?"),
    ]


def test_render_template_can_use_metadata():
    task = Task(
        name="t",
        samples=[Sample(input="x", metadata={"lang": "fr"})],
        validators=[ok],
        prompt="Answer in {lang}: {input}",
    )
    assert task.render(task.load()[0])[0].content == "Answer in fr: x"


def test_render_with_callable_returning_messages():
    task = Task(
        name="t",
        samples=[Sample(input="x")],
        validators=[ok],
        prompt=lambda s: [Message("user", f"<{s.input}>")],
    )
    assert task.render(task.load()[0])[0].content == "<x>"


def test_render_without_prompt_passes_input_through():
    task = Task(name="t", samples=[Sample(input="raw")], validators=[ok])
    assert task.render(task.load()[0])[0].content == "raw"


def test_subset_is_stable_for_a_seed():
    samples = [Sample(input=str(i), id=str(i)) for i in range(50)]
    task = Task(name="t", samples=samples, validators=[ok])
    first = [s.id for s in task.subset(5, seed=7).load()]
    second = [s.id for s in task.subset(5, seed=7).load()]
    assert first == second
    assert [s.id for s in task.subset(5, seed=8).load()] != first


def test_subset_larger_than_dataset_returns_everything():
    task = Task(name="t", samples=[Sample(input="a"), Sample(input="b")], validators=[ok])
    assert len(task.subset(99).load()) == 2


def test_filter_keeps_matching_samples():
    task = Task(
        name="t",
        samples=[Sample(input="a", tags=("keep",)), Sample(input="b", tags=("drop",))],
        validators=[ok],
    )
    assert len(task.filter(lambda s: "keep" in s.tags).load()) == 1


def test_samples_from_records_keeps_extras_as_metadata():
    [sample] = samples_from_records(
        [{"input": "q", "target": "a", "id": "s1", "difficulty": "hard", "tags": "math"}]
    )
    assert sample.id == "s1"
    assert sample.metadata == {"difficulty": "hard"}
    assert sample.tags == ("math",)


def test_samples_from_records_parses_message_lists():
    [sample] = samples_from_records(
        [{"input": [{"role": "user", "content": "hi"}], "target": "yo"}]
    )
    assert isinstance(sample.input, list)
    assert sample.input[0].content == "hi"


def test_samples_from_records_complains_about_missing_input():
    with pytest.raises(ConfigError, match="no 'input' key"):
        samples_from_records([{"question": "q"}])


def test_load_jsonl_roundtrip(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text(
        "\n".join(
            json.dumps({"input": f"q{i}", "target": f"a{i}"}) for i in range(3)
        )
        + "\n\n",  # trailing blank line is fine
        encoding="utf-8",
    )
    samples = load_jsonl(path)
    assert [s.target for s in samples] == ["a0", "a1", "a2"]


def test_load_jsonl_reports_the_bad_line(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text('{"input": "ok"}\nnot json\n', encoding="utf-8")
    with pytest.raises(ConfigError, match=r"data\.jsonl:2"):
        load_jsonl(path)


def test_load_jsonl_missing_file():
    with pytest.raises(ConfigError, match="not found"):
        load_jsonl("definitely/not/here.jsonl")


def test_from_jsonl_names_task_after_file(tmp_path):
    path = tmp_path / "arithmetic.jsonl"
    path.write_text('{"input": "1+1", "target": "2"}\n', encoding="utf-8")
    task = Task.from_jsonl(path, validators=[ok])
    assert task.name == "arithmetic"
    assert task.metadata["source"] == str(path)


def test_validator_decorator_sets_name():
    @validator("my_check")
    def f(sample, completion):
        return True

    assert f.name == "my_check"
