"""Tests for the HTTP adapter's response mapping (pure, no network)."""

from __future__ import annotations

from ragdx.integrations.http import DEFAULT_MAPPING, _map_answer, _map_chunks


def test_default_mapping():
    data = {"chunks": [{"text": "t1", "score": 0.5}, {"text": "t2"}], "answer": "A"}
    assert _map_chunks(data, DEFAULT_MAPPING) == [{"text": "t1", "score": 0.5}, {"text": "t2"}]
    assert _map_answer(data, DEFAULT_MAPPING) == "A"


def test_custom_keys():
    data = {"passages": [{"body": "p1", "relevance": 0.9}], "reply": "R"}
    mapping = {"chunks": "passages", "text": "body", "score": "relevance", "answer": "reply"}
    assert _map_chunks(data, mapping) == [{"text": "p1", "score": 0.9}]
    assert _map_answer(data, mapping) == "R"


def test_string_chunks():
    data = {"chunks": ["s1", "s2"], "answer": "A"}
    assert _map_chunks(data, DEFAULT_MAPPING) == [{"text": "s1"}, {"text": "s2"}]


def test_missing_fields():
    assert _map_chunks({}, DEFAULT_MAPPING) == []
    assert _map_answer({}, DEFAULT_MAPPING) == ""


def test_non_numeric_score_dropped():
    data = {"chunks": [{"text": "t", "score": "high"}]}
    assert _map_chunks(data, DEFAULT_MAPPING) == [{"text": "t"}]
