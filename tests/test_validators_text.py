import pytest

from evalith.errors import ConfigError
from evalith.types import Completion, Sample
from evalith.validators import (
    contains,
    exact_match,
    length_between,
    normalize,
    not_contains,
    numeric_close,
    one_of,
    regex_match,
)


def score(validator, text, target=None, **sample_kw):
    return validator(Sample(input="q", target=target, **sample_kw), Completion(text))


def test_normalize_defaults_to_whitespace_and_case_only():
    assert normalize("  The   Answer.  ") == "the answer."
    assert normalize("The Answer.", case=True) == "The Answer."
    assert normalize("The Answer.", punctuation=True) == "the answer"
    assert normalize("the a answer", articles=True) == "answer"


def test_exact_match_ignores_case_and_spacing_by_default():
    assert score(exact_match(), "  PARIS ", "Paris").passed


def test_exact_match_is_case_sensitive_when_asked():
    assert not score(exact_match(case_sensitive=True), "paris", "Paris").passed


def test_exact_match_accepts_any_of_a_list_target():
    s = score(exact_match(), "NYC", ["New York", "NYC"])
    assert s.passed
    assert s.details["expected"] == ["new york", "nyc"]


def test_exact_match_reports_what_it_got():
    s = score(exact_match(), "Lyon", "Paris")
    assert not s.passed
    assert "lyon" in s.reason and "paris" in s.reason


def test_exact_match_with_extractor():
    v = exact_match(extract=lambda t: t.rsplit(":", 1)[-1])
    assert score(v, "Answer: Paris", "Paris").passed


def test_exact_match_without_target_is_a_config_error():
    with pytest.raises(ConfigError, match="no target"):
        score(exact_match(), "anything", None)


def test_contains_falls_back_to_target():
    assert score(contains(), "the capital is Paris, France", "Paris").passed


def test_contains_require_all():
    v = contains(["alpha", "beta"], require="all")
    assert not score(v, "only alpha here").passed
    assert score(v, "alpha and beta").passed


def test_contains_rejects_bad_require():
    with pytest.raises(ConfigError):
        contains("x", require="some")


def test_not_contains_catches_forbidden_strings():
    s = score(not_contains(["I cannot", "As an AI"]), "As an AI language model, no.")
    assert not s.passed
    assert s.details["hits"] == ["As an AI"]


def test_regex_match_plain():
    assert score(regex_match(r"\d{4}"), "the year 2025").passed
    assert not score(regex_match(r"\d{4}"), "no digits").passed


def test_regex_match_full_requires_whole_string():
    assert not score(regex_match(r"\d+", full=True), "n=42").passed
    assert score(regex_match(r"\d+", full=True), "42").passed


def test_regex_match_with_capture_group_compares_to_target():
    v = regex_match(r"answer is (\w+)", group=1)
    assert score(v, "The answer is Paris.", "paris").passed
    assert not score(v, "The answer is Lyon.", "paris").passed


def test_numeric_close_picks_the_last_number_by_default():
    v = numeric_close(abs_tol=0.01)
    assert score(v, "First I tried 3, then 7, so the answer is 42", 42).passed


def test_numeric_close_can_pick_the_first():
    v = numeric_close(pick="first", abs_tol=0.01)
    assert score(v, "42 is my answer, not 7", 42).passed


def test_numeric_close_handles_thousands_separators():
    assert score(numeric_close(abs_tol=0.5), "about 1,234", 1234).passed


def test_numeric_close_relative_tolerance():
    v = numeric_close(rel_tol=0.01)
    assert score(v, "99.5", 100).passed
    assert not score(v, "95", 100).passed


def test_numeric_close_with_no_number():
    s = score(numeric_close(), "I don't know", 5)
    assert not s.passed and "no number" in s.reason


def test_numeric_close_needs_a_numeric_target():
    with pytest.raises(ConfigError, match="not numeric"):
        score(numeric_close(), "5", "not a number")


def test_one_of_needs_exactly_one_choice_present():
    v = one_of(["A", "B", "C"])
    assert score(v, "The answer is B.", "B").passed
    ambiguous = score(v, "Could be A or B", "B")
    assert not ambiguous.passed
    assert "exactly one" in ambiguous.reason


def test_one_of_wrong_pick():
    s = score(one_of(["A", "B"]), "I pick A", "B")
    assert not s.passed and s.details["picked"] == "A"


def test_length_between_chars_and_words():
    assert score(length_between(1, 10), "short").passed
    assert not score(length_between(1, 3), "much too long").passed
    assert score(length_between(2, 3, unit="words"), "two words").passed


def test_length_between_rejects_empty():
    assert not score(length_between(1), "").passed
