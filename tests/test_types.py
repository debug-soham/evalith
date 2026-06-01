import pytest

from evalith.types import Completion, Message, RunResult, Sample, SampleResult, Score, Usage


def test_score_rejects_out_of_range():
    with pytest.raises(ValueError, match=r"must be in \[0, 1\]"):
        Score("x", 1.5)
    with pytest.raises(ValueError):
        Score("x", -0.1)


def test_score_infers_passed_from_value():
    assert Score("x", 1.0).passed is True
    assert Score("x", 0.99).passed is False
    # an explicit threshold wins over the default
    assert Score("x", 0.6, True).passed is True


def test_score_boolean_helper():
    s = Score.boolean("x", False, "nope", detail=1)
    assert (s.value, s.passed, s.reason, s.details) == (0.0, False, "nope", {"detail": 1})


def test_sample_messages_adds_system_once():
    s = Sample(input="hi")
    assert [m.role for m in s.messages(system="be nice")] == ["system", "user"]

    already = Sample(input=[Message("system", "mine"), Message("user", "hi")])
    turns = already.messages(system="be nice")
    assert [m.content for m in turns] == ["mine", "hi"]


def test_sample_result_passes_only_if_all_validators_pass():
    r = SampleResult(sample=Sample(input="x"), scores=[Score("a", 1.0), Score("b", 1.0)])
    assert r.passed
    r.scores.append(Score("c", 0.0))
    assert not r.passed


def test_sample_result_with_no_scores_does_not_pass():
    assert not SampleResult(sample=Sample(input="x")).passed


def test_errored_sample_scores_zero_even_with_scores():
    r = SampleResult(sample=Sample(input="x"), scores=[Score("a", 1.0)], error="boom")
    assert r.value == 0.0
    assert not r.passed


def test_usage_adds():
    assert (Usage(1, 2) + Usage(3, 4)).to_dict()["total_tokens"] == 10


def _result(*values: float) -> SampleResult:
    return SampleResult(
        sample=Sample(input="x"),
        completion=Completion("y"),
        scores=[Score(f"v{i}", v) for i, v in enumerate(values)],
    )


def test_run_result_accuracy_vs_mean_score():
    run = RunResult(task="t", model="m", results=[_result(1.0, 1.0), _result(1.0, 0.0)])
    # second sample has a failing validator, so accuracy counts it as a miss
    assert run.accuracy == 0.5
    # ...but it still earned half credit
    assert run.mean_score == 0.75


def test_run_result_handles_empty():
    run = RunResult(task="t", model="m")
    assert run.accuracy == 0.0
    assert run.mean_score == 0.0
    assert run.by_validator() == {}


def test_run_result_filter_by_tag():
    a = SampleResult(sample=Sample(input="x", tags=("easy",)), scores=[Score("v", 1.0)])
    b = SampleResult(sample=Sample(input="y", tags=("hard",)), scores=[Score("v", 0.0)])
    run = RunResult(task="t", model="m", results=[a, b])
    assert run.filter(tag="easy") == [a]
    assert run.filter(passed=False) == [b]


def test_run_result_to_dict_can_omit_samples():
    run = RunResult(task="t", model="m", results=[_result(1.0)])
    assert "results" not in run.to_dict(include_samples=False)
    assert "results" in run.to_dict()
