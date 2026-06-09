import json

import pytest

from evalith import Sample, Task
from evalith.contamination import (
    BIGBENCH_CANARY,
    NgramIndex,
    canary_guard,
    find_canaries,
    jaccard,
    longest_common_token_run,
    new_canary,
    ngram_hashes,
    ngrams,
    overlap_fraction,
    probe_memorization,
    scan_task,
    strip_canaries,
    tokenize,
)
from evalith.errors import ConfigError
from evalith.models.mock import FunctionModel
from evalith.types import Completion
from evalith.types import Sample as S
from evalith.validators import exact_match

PASSAGE = (
    "The mitochondrion is a double membrane bound organelle found in most "
    "eukaryotic organisms generating most of the chemical energy needed to "
    "power the biochemical reactions of the cell."
)
OTHER = (
    "Monsoon rainfall along the western coast peaks between June and "
    "September each year, driven by moist winds from the Arabian Sea."
)


def test_tokenize_drops_punctuation_and_case():
    assert tokenize("Hello, World!  It's fine.") == ["hello", "world", "it", "s", "fine"]


def test_tokenize_folds_accents():
    assert tokenize("café") == ["cafe"]


def test_ngrams_sliding_window():
    assert list(ngrams(["a", "b", "c"], 2)) == [("a", "b"), ("b", "c")]


def test_ngrams_shorter_than_n_yields_nothing():
    assert list(ngrams(["a"], 3)) == []


def test_ngrams_rejects_bad_n():
    with pytest.raises(ValueError):
        list(ngrams(["a"], 0))


def test_identical_text_has_full_overlap():
    a = ngram_hashes(PASSAGE, 5)
    assert overlap_fraction(a, a) == 1.0
    assert jaccard(a, a) == 1.0


def test_unrelated_text_has_no_overlap():
    a = ngram_hashes(PASSAGE, 5)
    b = ngram_hashes(OTHER, 5)
    assert overlap_fraction(a, b) == 0.0


def test_overlap_is_asymmetric_but_jaccard_is_not():
    short = ngram_hashes(" ".join(PASSAGE.split()[:10]), 5)
    long = ngram_hashes(PASSAGE + " " + OTHER, 5)
    # the short passage is entirely inside the long one
    assert overlap_fraction(short, long) == 1.0
    assert overlap_fraction(long, short) < 1.0
    assert jaccard(short, long) < 1.0


def test_formatting_changes_do_not_hide_contamination():
    a = ngram_hashes(PASSAGE, 5)
    reformatted = PASSAGE.upper().replace(" ", "\n  ").replace(",", "")
    assert overlap_fraction(a, ngram_hashes(reformatted, 5)) == 1.0


def test_longest_common_token_run():
    assert longest_common_token_run("the quick brown fox runs", "a quick brown fox sits") == 3
    assert longest_common_token_run("abc def", "xyz") == 0
    assert longest_common_token_run("", "anything") == 0


def test_index_finds_an_exact_copy():
    index = NgramIndex(n=5)
    index.add(PASSAGE, "bio.txt")
    index.add(OTHER, "weather.txt")

    hit = index.lookup(PASSAGE)
    assert hit.fraction == 1.0
    assert hit.doc_ids == ["bio.txt"]
    assert not hit.clean


def test_index_misses_unrelated_text():
    index = NgramIndex(n=5)
    index.add(PASSAGE, "bio.txt")
    hit = index.lookup("Completely different words about unrelated subjects entirely")
    assert hit.fraction == 0.0
    assert hit.clean


def test_index_reports_short_text_as_unscoreable_not_clean():
    index = NgramIndex(n=13)
    index.add(PASSAGE, "bio.txt")
    hit = index.lookup("too short")
    # total == 0 means "cannot tell", which must not read as a clean result
    assert hit.total == 0
    assert hit.fraction == 0.0


def test_index_contains_respects_the_threshold():
    index = NgramIndex(n=5)
    index.add(PASSAGE, "bio.txt")
    half = " ".join(PASSAGE.split()[:12]) + " some novel trailing words here now ok"
    assert index.contains(PASSAGE, threshold=0.9)
    assert not index.contains(half, threshold=0.95)


def test_index_counts_documents():
    index = NgramIndex(n=5)
    index.add_many([PASSAGE, OTHER])
    assert index.doc_count == 2
    assert len(index) > 0
    assert "docs=2" in repr(index)


def test_index_add_file_jsonl(tmp_path):
    path = tmp_path / "corpus.jsonl"
    path.write_text(
        json.dumps({"text": PASSAGE}) + "\n" + json.dumps({"text": OTHER}) + "\n",
        encoding="utf-8",
    )
    index = NgramIndex(n=5)
    assert index.add_file(path, key="text") == 2
    assert index.lookup(PASSAGE).fraction == 1.0


def test_index_add_file_skips_corrupt_lines(tmp_path):
    path = tmp_path / "corpus.jsonl"
    path.write_text(
        json.dumps({"text": PASSAGE}) + "\nnot json at all\n", encoding="utf-8"
    )
    index = NgramIndex(n=5)
    assert index.add_file(path, key="text") == 1


def test_index_add_file_plain_text(tmp_path):
    path = tmp_path / "corpus.txt"
    path.write_text(PASSAGE, encoding="utf-8")
    index = NgramIndex(n=5)
    index.add_file(path)
    assert index.lookup(PASSAGE).fraction == 1.0


def test_index_add_file_missing():
    with pytest.raises(ConfigError, match="not found"):
        NgramIndex().add_file("nope.jsonl")


def test_index_save_and_load_roundtrip(tmp_path):
    index = NgramIndex(n=5)
    index.add(PASSAGE, "bio.txt")
    path = tmp_path / "idx.bin"
    index.save(path)

    loaded = NgramIndex.load(path)
    assert loaded.n == 5
    assert loaded.doc_count == index.doc_count
    assert len(loaded) == len(index)
    assert loaded.lookup(PASSAGE).doc_ids == ["bio.txt"]


def test_loading_a_non_index_file_fails_clearly(tmp_path):
    path = tmp_path / "junk.bin"
    path.write_bytes(b"definitely not an index")
    with pytest.raises(ConfigError, match="not an evalith index"):
        NgramIndex.load(path)


def test_canary_detection():
    assert find_canaries(f"preamble {BIGBENCH_CANARY} tail") == [BIGBENCH_CANARY]
    assert find_canaries("nothing here") == []


def test_canary_detection_is_case_insensitive():
    assert find_canaries(BIGBENCH_CANARY.upper()) == [BIGBENCH_CANARY]


def test_any_guid_mode_catches_unknown_canaries():
    mine = new_canary()
    assert find_canaries(f"x {mine} y") == []
    assert mine in find_canaries(f"x {mine} y", any_guid=True)


def test_strip_canaries():
    assert BIGBENCH_CANARY not in strip_canaries(f"a {BIGBENCH_CANARY} b")


def test_canary_guard_validator():
    v = canary_guard()
    clean = v(S(input="q"), Completion("a normal answer"))
    assert clean.passed
    dirty = v(S(input="q"), Completion(f"I recall {BIGBENCH_CANARY}"))
    assert not dirty.passed
    assert dirty.details["canaries"] == [BIGBENCH_CANARY]


def _task(samples):
    return Task(name="t", samples=samples, validators=[exact_match()])


def test_scan_flags_the_contaminated_sample():
    index = NgramIndex(n=5)
    index.add(PASSAGE, "bio.txt")

    task = _task(
        [
            Sample(id="dirty", input=PASSAGE, target="x"),
            Sample(id="clean", input=OTHER, target="y"),
        ]
    )
    report = scan_task(task, index, threshold=0.5)
    assert [f.sample_id for f in report.flagged] == ["dirty"]
    assert not report.clean
    assert report.rate == 0.5


def test_scan_without_an_index_still_checks_canaries():
    task = _task([Sample(id="c", input=f"q {BIGBENCH_CANARY}", target="x")])
    report = scan_task(task)
    assert report.method == "canary only"
    assert len(report.flagged) == 1


def test_scan_separates_too_short_from_clean():
    index = NgramIndex(n=13)
    index.add(PASSAGE, "bio.txt")
    task = _task([Sample(id="tiny", input="hi", target="yo")])
    report = scan_task(task, index)
    assert report.skipped and report.skipped[0].sample_id == "tiny"
    assert not report.flagged


def test_scan_uses_the_rendered_prompt_by_default():
    index = NgramIndex(n=5)
    index.add("What is the capital of France? It is Paris.", "quiz.txt")
    task = Task(
        name="t",
        samples=[Sample(id="fr", input="France", target="Paris")],
        validators=[exact_match()],
        prompt="What is the capital of {input}?",
    )
    assert scan_task(task, index, threshold=0.5).flagged
    # the raw input alone is three tokens and says nothing
    assert not scan_task(task, index, threshold=0.5, render=False).flagged


def test_scan_summary_mentions_canaries():
    task = _task([Sample(id="c", input=f"{PASSAGE} {BIGBENCH_CANARY}", target="x")])
    assert "CANARIES FOUND" in scan_task(task).summary()


def test_report_serialises():
    index = NgramIndex(n=5)
    index.add(PASSAGE, "bio.txt")
    payload = scan_task(_task([Sample(id="d", input=PASSAGE, target="x")]), index).to_dict()
    assert payload["n_flagged"] == 1
    assert payload["findings"][0]["sample_id"] == "d"


async def test_memorization_probe_catches_a_regurgitating_model():
    def regurgitate(messages):
        # pretend the model memorised the passage and can finish it
        return "generating most of the chemical energy needed to power the biochemical reactions of the cell"

    report = await probe_memorization(
        [S(id="memo", input=PASSAGE)],
        FunctionModel(regurgitate),
        min_run=8,
    )
    assert report.findings[0].memorized_run >= 8
    assert report.flagged
    assert not report.uses_overlap


async def test_memorization_probe_ignores_a_model_that_does_not_know():
    report = await probe_memorization(
        [S(id="memo", input=PASSAGE)],
        FunctionModel(lambda m: "I have no idea what comes next here."),
        min_run=8,
    )
    assert not report.flagged


async def test_memorization_probe_skips_short_samples():
    report = await probe_memorization(
        [S(id="tiny", input="too short")],
        FunctionModel(lambda m: "whatever"),
        min_run=30,
    )
    assert "too short" in report.findings[0].note


async def test_memorization_probe_survives_a_failing_model():
    def broken(messages):
        raise RuntimeError("provider down")

    report = await probe_memorization(
        [S(id="x", input=PASSAGE)], FunctionModel(broken), min_run=5
    )
    assert "probe failed" in report.findings[0].note
    assert not report.flagged
