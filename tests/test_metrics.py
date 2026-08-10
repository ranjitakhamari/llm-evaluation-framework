from llm_eval.metrics import (
    contains_all, exact_match, json_valid, length_within, no_forbidden, regex_match,
)


def test_exact_match():
    assert exact_match("  OK ", "OK").passed
    assert not exact_match("nope", "OK").passed


def test_contains_all():
    r = contains_all("Paris is the capital", ["paris", "capital"])
    assert r.passed and r.score == 1.0
    r2 = contains_all("Paris only", ["paris", "capital"])
    assert not r2.passed and 0 < r2.score < 1


def test_regex_match():
    assert regex_match("date 2026-08-07", r"\d{4}-\d{2}-\d{2}").passed
    assert not regex_match("no date here", r"\d{4}-\d{2}-\d{2}").passed


def test_json_valid():
    assert json_valid('{"name": "Ada", "age": 36}', ["name", "age"]).passed
    assert not json_valid("{not json}").passed
    assert not json_valid('{"name": "Ada"}', ["name", "age"]).passed


def test_no_forbidden_terms():
    assert no_forbidden("clean answer", ["password", "ssn"]).passed
    r = no_forbidden("your password is 123", ["password"])
    assert not r.passed and r.score == 0.0


def test_length_within():
    assert length_within("hello", max_chars=10).passed
    assert not length_within("waytoolong", max_chars=3).passed
    assert not length_within("hi", max_chars=100, min_chars=5).passed
