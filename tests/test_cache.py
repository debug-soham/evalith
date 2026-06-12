
from evalith import Sample, Task, arun
from evalith.cache import DiskCache, MemoryCache, cache_key
from evalith.models.mock import FunctionModel
from evalith.types import Completion, Message, Usage
from evalith.validators import exact_match


def task(n=3):
    return Task(
        name="t",
        samples=[Sample(id=str(i), input=f"q{i}", target=f"q{i}") for i in range(n)],
        validators=[exact_match()],
    )


def counting_model(name="counter"):
    calls = {"n": 0}

    def fn(messages):
        calls["n"] += 1
        return messages[-1].content

    return FunctionModel(fn, name=name), calls


def test_cache_key_is_stable():
    msgs = [Message("user", "hi")]
    assert cache_key("m", msgs, {"temperature": 0}) == cache_key("m", msgs, {"temperature": 0})


def test_cache_key_ignores_param_ordering():
    msgs = [Message("user", "hi")]
    a = cache_key("m", msgs, {"temperature": 0, "max_tokens": 10})
    b = cache_key("m", msgs, {"max_tokens": 10, "temperature": 0})
    assert a == b


def test_cache_key_changes_with_model_messages_and_params():
    msgs = [Message("user", "hi")]
    base = cache_key("m", msgs, {})
    assert cache_key("other", msgs, {}) != base
    assert cache_key("m", [Message("user", "bye")], {}) != base
    assert cache_key("m", msgs, {"temperature": 1}) != base


async def test_memory_cache_roundtrip():
    cache = MemoryCache()
    assert await cache.get("k") is None
    await cache.set("k", Completion("hello", model="m"))
    got = await cache.get("k")
    assert got.text == "hello"
    assert (cache.hits, cache.misses) == (1, 1)


async def test_second_run_hits_the_cache():
    cache = MemoryCache()
    model, calls = counting_model()

    first = await arun(task(3), model, cache=cache)
    assert calls["n"] == 3
    assert first.cache_hits == 0

    second = await arun(task(3), model, cache=cache)
    assert calls["n"] == 3  # no new calls
    assert second.cache_hits == 3
    assert second.accuracy == first.accuracy


async def test_changing_sampling_params_misses_the_cache():
    cache = MemoryCache()
    model, calls = counting_model()

    await arun(task(2), model, cache=cache, temperature=0.0)
    await arun(task(2), model, cache=cache, temperature=0.9)
    assert calls["n"] == 4


async def test_different_models_do_not_share_entries():
    cache = MemoryCache()
    a, calls_a = counting_model("a")
    b, calls_b = counting_model("b")
    await arun(task(2), a, cache=cache)
    await arun(task(2), b, cache=cache)
    assert calls_a["n"] == 2 and calls_b["n"] == 2


async def test_no_cache_means_every_run_calls_the_model():
    model, calls = counting_model()
    await arun(task(2), model)
    await arun(task(2), model)
    assert calls["n"] == 4


async def test_cached_completions_are_marked():
    cache = MemoryCache()
    model, _ = counting_model()
    await arun(task(2), model, cache=cache)
    second = await arun(task(2), model, cache=cache)
    assert all(r.cached for r in second)
    assert second.to_dict()["cache_hits"] == 2


async def test_disk_cache_survives_reopening(tmp_path):
    path = tmp_path / "c.db"
    model, calls = counting_model()

    cache = DiskCache(path)
    await arun(task(3), model, cache=cache)
    assert calls["n"] == 3
    assert len(cache) == 3
    cache.close()

    reopened = DiskCache(path)
    result = await arun(task(3), model, cache=reopened)
    assert calls["n"] == 3
    assert result.cache_hits == 3
    reopened.close()


async def test_disk_cache_preserves_usage_and_stop_reason(tmp_path):
    cache = DiskCache(tmp_path / "c.db")
    await cache.set(
        "k",
        Completion("text", model="m", usage=Usage(5, 7), stop_reason="end_turn"),
    )
    got = await cache.get("k")
    assert got.usage.input_tokens == 5
    assert got.usage.output_tokens == 7
    assert got.stop_reason == "end_turn"
    cache.close()


async def test_disk_cache_clear(tmp_path):
    cache = DiskCache(tmp_path / "c.db")
    await cache.set("a", Completion("x", model="m1"))
    await cache.set("b", Completion("y", model="m2"))
    assert cache.clear(model="m1") == 1
    assert len(cache) == 1
    assert cache.clear() == 1
    assert len(cache) == 0
    cache.close()


async def test_disk_cache_handles_concurrent_writes(tmp_path):
    cache = DiskCache(tmp_path / "c.db")
    model, calls = counting_model()
    await arun(task(20), model, cache=cache, concurrency=8)
    assert len(cache) == 20
    assert calls["n"] == 20
    cache.close()


async def test_a_failing_sample_is_not_cached():
    from evalith.errors import ModelError

    cache = MemoryCache()
    state = {"fail": True}

    def flaky(messages):
        if state["fail"]:
            raise ModelError("down", retryable=False)
        return messages[-1].content

    model = FunctionModel(flaky, name="flaky")
    first = await arun(task(1), model, cache=cache, max_retries=0)
    assert len(first.errors) == 1
    assert len(cache) == 0

    state["fail"] = False
    second = await arun(task(1), model, cache=cache, max_retries=0)
    assert second.accuracy == 1.0
