import asyncio

import pytest

from evalith import Sample, Task
from evalith.errors import EvalithError, ModelError
from evalith.models.base import BaseModel
from evalith.models.mock import EchoModel, FunctionModel, ScriptedModel
from evalith.runner import RunConfig, arun, compare, run
from evalith.types import Completion, Score
from evalith.validators import exact_match, validator


@validator("always_pass")
def always_pass(sample, completion):
    return True


@validator("explodes")
def explodes(sample, completion):
    raise RuntimeError("validator is broken")


@validator("slow_async")
async def slow_async(sample, completion):
    await asyncio.sleep(0)
    return Score("slow_async", 1.0)


def simple_task(n=3, validators=None):
    return Task(
        name="t",
        samples=[Sample(input=f"q{i}", target=f"q{i}", id=str(i)) for i in range(n)],
        validators=validators or [exact_match()],
    )


async def test_echo_model_scores_perfectly():
    result = await arun(simple_task(), EchoModel())
    assert result.accuracy == 1.0
    assert len(result) == 3


async def test_results_keep_dataset_order_despite_concurrency():
    async def jittered(messages):
        # later samples finish first
        text = messages[-1].content
        await asyncio.sleep(0.02 - 0.005 * int(text[1:]))
        return text

    result = await arun(simple_task(4), FunctionModel(jittered), concurrency=4)
    assert [r.sample.id for r in result] == ["0", "1", "2", "3"]


async def test_async_validators_are_awaited():
    result = await arun(simple_task(validators=[slow_async]), EchoModel())
    assert result.accuracy == 1.0


async def test_a_broken_validator_fails_only_its_sample():
    task = simple_task(2, validators=[always_pass, explodes])
    result = await arun(task, EchoModel())
    assert result.accuracy == 0.0
    assert all("validator is broken" in r.error for r in result)
    # the other validator still ran
    assert all(r.score("always_pass") is not None for r in result)


async def test_model_failure_is_captured_not_raised():
    def boom(messages):
        raise ModelError("dead", retryable=False)

    result = await arun(simple_task(2), FunctionModel(boom), max_retries=0)
    assert len(result.errors) == 2
    assert result.accuracy == 0.0
    assert "dead" in result.errors[0].error


async def test_retryable_errors_are_retried_then_succeed():
    attempts = {"n": 0}

    def flaky(messages):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise ModelError("try again", retryable=True)
        return messages[-1].content

    task = simple_task(1)
    result = await arun(task, FunctionModel(flaky), max_retries=3, backoff_base=0.0)
    assert result.accuracy == 1.0
    assert attempts["n"] == 3


async def test_non_retryable_errors_are_not_retried():
    attempts = {"n": 0}

    def hard_fail(messages):
        attempts["n"] += 1
        raise ModelError("permanent", retryable=False)

    await arun(simple_task(1), FunctionModel(hard_fail), max_retries=5, backoff_base=0.0)
    assert attempts["n"] == 1


async def test_retries_give_up_and_report_the_last_error():
    def always_fail(messages):
        raise ModelError("still down", retryable=True)

    result = await arun(
        simple_task(1), FunctionModel(always_fail), max_retries=2, backoff_base=0.0
    )
    assert "still down" in result.errors[0].error


async def test_sample_timeout_is_enforced():
    async def hang(messages):
        await asyncio.sleep(5)
        return "too late"

    result = await arun(
        simple_task(1),
        FunctionModel(hang),
        sample_timeout_s=0.05,
        max_retries=0,
    )
    assert "exceeded" in result.errors[0].error


async def test_concurrency_limit_is_respected():
    live = {"now": 0, "peak": 0}

    async def track(messages):
        live["now"] += 1
        live["peak"] = max(live["peak"], live["now"])
        await asyncio.sleep(0.01)
        live["now"] -= 1
        return messages[-1].content

    await arun(simple_task(10), FunctionModel(track), concurrency=3)
    assert live["peak"] <= 3


async def test_fail_fast_stops_the_run():
    def boom(messages):
        raise ModelError("nope", retryable=False)

    with pytest.raises(EvalithError, match="fail_fast"):
        await arun(simple_task(5), FunctionModel(boom), fail_fast=True, max_retries=0)


async def test_progress_callback_reports_every_sample():
    seen = []
    await arun(simple_task(4), EchoModel(), progress=seen.append, concurrency=2)
    assert [p.done for p in seen] == [1, 2, 3, 4]
    assert seen[-1].fraction == 1.0


async def test_unknown_kwargs_become_sampling_params():
    captured = {}

    class Recorder(BaseModel):
        async def _complete(self, messages, params):
            captured["temperature"] = params.temperature
            captured["max_tokens"] = params.max_tokens
            return Completion(text=messages[-1].content)

    await arun(simple_task(1), Recorder("rec"), temperature=0.7, max_tokens=64)
    assert captured == {"temperature": 0.7, "max_tokens": 64}


async def test_config_object_and_overrides_combine():
    config = RunConfig(concurrency=2, max_retries=1)
    result = await arun(simple_task(1), EchoModel(), config, concurrency=5)
    assert result.metadata["concurrency"] == 5


async def test_compare_runs_each_model():
    task = simple_task(2)
    results = await compare(
        task, [EchoModel(name="a"), ScriptedModel(["wrong", "wrong"], name="b")]
    )
    assert set(results) == {"a", "b"}
    assert results["a"].accuracy == 1.0
    assert results["b"].accuracy == 0.0


def test_sync_run_wrapper():
    assert run(simple_task(2), EchoModel()).accuracy == 1.0


async def test_sync_run_refuses_inside_a_loop():
    with pytest.raises(EvalithError, match="event loop"):
        run(simple_task(1), EchoModel())


async def test_usage_is_summed_across_samples():
    result = await arun(simple_task(3), EchoModel())
    assert result.usage.total_tokens > 0
    assert result.usage.input_tokens == sum(
        r.completion.usage.input_tokens for r in result
    )
