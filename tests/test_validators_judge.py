import pytest

from evalith import Sample, Task, arun
from evalith.errors import ConfigError
from evalith.models.mock import FunctionModel, ScriptedModel
from evalith.types import Completion
from evalith.validators import llm_judge


def judge_saying(text):
    return FunctionModel(lambda m: text, name="judge")


async def grade(validator, answer="an answer", target=None):
    return await validator(Sample(input="a question", target=target), Completion(answer))


async def test_binary_pass():
    s = await grade(llm_judge(judge_saying("Looks right.\nVERDICT: PASS"), "be correct"))
    assert s.passed and s.value == 1.0
    assert s.reason == "Looks right."


async def test_binary_fail():
    s = await grade(llm_judge(judge_saying("Missed the point.\nVERDICT: FAIL"), "be correct"))
    assert not s.passed and s.value == 0.0
    assert "Missed the point" in s.reason


async def test_verdict_is_case_insensitive():
    s = await grade(llm_judge(judge_saying("verdict: pass"), "r"))
    assert s.passed


async def test_unparseable_verdict_scores_zero_without_raising():
    s = await grade(llm_judge(judge_saying("I'm not sure really"), "r"))
    assert not s.passed
    assert "could not read the judge's verdict" in s.reason
    assert s.details["stage"] == "parse"


async def test_a_failing_judge_call_scores_zero():
    def broken(messages):
        raise RuntimeError("judge API down")

    s = await grade(llm_judge(FunctionModel(broken, name="j"), "r"))
    assert not s.passed
    assert "judge call failed" in s.reason
    assert s.details["stage"] == "call"


async def test_graded_scale_normalises():
    v = llm_judge(judge_saying("Decent.\nSCORE: 4"), "r", scale=(1, 5))
    s = await grade(v)
    assert s.value == pytest.approx(0.75)
    # default threshold is the top of the scale
    assert not s.passed


async def test_graded_scale_with_a_threshold():
    v = llm_judge(judge_saying("SCORE: 4"), "r", scale=(1, 5), pass_at=4)
    assert (await grade(v)).passed


async def test_graded_scale_clamps_out_of_range_scores():
    top = await grade(llm_judge(judge_saying("SCORE: 99"), "r", scale=(1, 5)))
    bottom = await grade(llm_judge(judge_saying("SCORE: -4"), "r", scale=(1, 5)))
    assert top.value == 1.0
    assert bottom.value == 0.0


async def test_rejects_a_backwards_scale():
    with pytest.raises(ConfigError, match="low < high"):
        llm_judge(judge_saying("x"), "r", scale=(5, 1))


async def test_requires_a_rubric():
    with pytest.raises(ConfigError, match="rubric"):
        llm_judge(judge_saying("x"), "   ")


async def test_the_prompt_carries_rubric_answer_and_reference():
    seen = {}

    def capture(messages):
        seen["prompt"] = messages[-1].content
        return "VERDICT: PASS"

    v = llm_judge(FunctionModel(capture, name="j"), "must mention Paris")
    await grade(v, answer="The capital is Paris.", target="Paris")

    assert "must mention Paris" in seen["prompt"]
    assert "The capital is Paris." in seen["prompt"]
    assert "a question" in seen["prompt"]
    assert "Reference answer" in seen["prompt"]


async def test_reference_is_omitted_when_there_is_no_target():
    seen = {}

    def capture(messages):
        seen["prompt"] = messages[-1].content
        return "VERDICT: PASS"

    await grade(llm_judge(FunctionModel(capture, name="j"), "r"), target=None)
    assert "Reference answer" not in seen["prompt"]


async def test_custom_parser():
    v = llm_judge(
        judge_saying("quality=0.4"),
        "r",
        parse=lambda t: (float(t.split("=")[1]), False),
    )
    s = await grade(v)
    assert s.value == pytest.approx(0.4)


async def test_judge_details_record_the_model_and_tokens():
    s = await grade(llm_judge(judge_saying("VERDICT: PASS"), "r"))
    assert s.details["judge_model"] == "judge"
    assert s.details["judge_tokens"] > 0


async def test_judge_inside_a_full_run():
    task = Task(
        name="t",
        samples=[Sample(id="a", input="q1"), Sample(id="b", input="q2")],
        validators=[llm_judge(ScriptedModel(["VERDICT: PASS", "VERDICT: FAIL"], name="j"), "r")],
    )
    result = await arun(task, ScriptedModel(["answer one", "answer two"]), concurrency=1)
    assert result.accuracy == 0.5
