import pytest

from evalith.errors import ConfigError
from evalith.types import Completion, Sample
from evalith.validators import (
    extract_json,
    has_keys,
    is_json,
    json_schema,
    json_subset,
    matches_model,
)

pydantic = pytest.importorskip("pydantic")
pytest.importorskip("jsonschema")


class Person(pydantic.BaseModel):
    name: str
    age: int


SCHEMA = {
    "type": "object",
    "required": ["name", "age"],
    "properties": {"name": {"type": "string"}, "age": {"type": "integer", "minimum": 0}},
}


def score(validator, text, target=None):
    return validator(Sample(input="q", target=target), Completion(text))


def test_extract_json_from_bare_json():
    assert extract_json('{"a": 1}') == {"a": 1}


def test_extract_json_from_a_fenced_block():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_extract_json_from_surrounding_prose():
    assert extract_json('Sure! {"a": 1} Hope that helps.') == {"a": 1}


def test_extract_json_ignores_braces_inside_strings():
    assert extract_json('Here: {"a": "}", "b": 2} done') == {"a": "}", "b": 2}


def test_extract_json_handles_escaped_quotes():
    assert extract_json(r'{"a": "say \"hi\"", "b": 1}') == {"a": 'say "hi"', "b": 1}


def test_extract_json_finds_arrays():
    assert extract_json("the list is [1, 2, 3] ok") == [1, 2, 3]


def test_extract_json_raises_when_there_is_none():
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_is_json_lenient_vs_strict():
    assert score(is_json(), 'blah {"a": 1} blah').passed
    assert not score(is_json(strict=True), 'blah {"a": 1} blah').passed
    assert score(is_json(strict=True), '{"a": 1}').passed


def test_json_schema_accepts_valid_payloads():
    s = score(json_schema(SCHEMA), '{"name": "Ada", "age": 36}')
    assert s.passed


def test_json_schema_allows_extra_properties():
    assert score(json_schema(SCHEMA), '{"name": "Ada", "age": 36, "x": 1}').passed


def test_json_schema_reports_the_offending_field():
    s = score(json_schema(SCHEMA), '{"name": "Ada", "age": "old"}')
    assert not s.passed
    assert "age" in s.reason
    assert s.details["stage"] == "schema"


def test_json_schema_distinguishes_parse_from_shape_failures():
    s = score(json_schema(SCHEMA), "I refuse")
    assert s.details["stage"] == "parse"


def test_json_schema_reports_missing_required_fields():
    s = score(json_schema(SCHEMA), '{"name": "Ada"}')
    assert not s.passed and "age" in s.reason


def test_json_schema_can_come_from_sample_metadata():
    v = json_schema()
    sample = Sample(input="q", metadata={"schema": SCHEMA})
    assert v(sample, Completion('{"name": "A", "age": 1}')).passed


def test_json_schema_without_any_schema_is_a_config_error():
    with pytest.raises(ConfigError, match="no schema"):
        score(json_schema(), '{"a": 1}')


def test_an_invalid_schema_is_a_config_error_not_a_zero():
    bad = {"type": "not-a-real-type"}
    with pytest.raises(ConfigError, match="schema itself is invalid"):
        score(json_schema(bad), '{"a": 1}')


def test_matches_model_accepts_and_rejects():
    assert score(matches_model(Person), '{"name": "Ada", "age": 36}').passed
    bad = score(matches_model(Person), '{"name": "Ada", "age": "old"}')
    assert not bad.passed and "age" in bad.reason


def test_json_subset_allows_extra_keys():
    assert score(json_subset(), '{"a": 1, "extra": 2}', {"a": 1}).passed


def test_json_subset_gives_partial_credit():
    s = score(json_subset(), '{"a": 1, "b": 99}', {"a": 1, "b": 2})
    assert not s.passed
    assert s.value == pytest.approx(0.5)


def test_json_subset_reports_missing_keys():
    s = score(json_subset(), '{"a": 1}', {"a": 1, "b": 2})
    assert "b: missing" in s.reason


def test_json_subset_descends_into_nested_objects():
    s = score(json_subset(), '{"a": {"b": {"c": 1}}}', {"a": {"b": {"c": 1}}})
    assert s.passed


def test_json_subset_reports_a_nested_path():
    s = score(json_subset(), '{"a": {"b": 2}}', {"a": {"b": 1}})
    assert "a.b" in s.reason


def test_json_subset_compares_arrays_positionally():
    assert score(json_subset(), '{"xs": [1, 2]}', {"xs": [1, 2]}).passed
    s = score(json_subset(), '{"xs": [1]}', {"xs": [1, 2]})
    assert "xs[1]: missing" in s.reason


def test_json_subset_type_mismatch():
    s = score(json_subset(), '{"a": "text"}', {"a": {"b": 1}})
    assert not s.passed and "expected object" in s.reason


def test_has_keys_partial_credit_and_dotted_paths():
    s = score(has_keys(["a", "b.c"]), '{"a": 1, "b": {}}')
    assert s.value == pytest.approx(0.5)
    assert score(has_keys(["a", "b.c"]), '{"a": 1, "b": {"c": 2}}').passed


def test_has_keys_needs_keys():
    with pytest.raises(ConfigError):
        has_keys([])
