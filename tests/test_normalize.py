"""Tests for Trace.from_raw normalization — pure, no LLM calls."""

from __future__ import annotations

import pytest

from ragdx.models import Trace


def test_canonical_fields():
    raw = {
        "id": "t1",
        "question": "What is the capital of France?",
        "expected_answer": "Paris",
        "chunks": ["France's capital is Paris.", "Paris is on the Seine."],
        "generated_answer": "Paris",
    }
    trace = Trace.from_raw(raw)
    assert trace.id == "t1"
    assert trace.question == "What is the capital of France?"
    assert trace.expected_answer == "Paris"
    assert trace.chunks == ["France's capital is Paris.", "Paris is on the Seine."]
    assert trace.generated_answer == "Paris"


def test_aliased_fields():
    # query -> question, contexts -> chunks, response -> generated_answer.
    raw = {
        "query": "Who wrote Beloved?",
        "expected_answer": "Toni Morrison",
        "contexts": ["Beloved is a 1987 novel by Toni Morrison."],
        "response": "Toni Morrison",
    }
    trace = Trace.from_raw(raw)
    assert trace.question == "Who wrote Beloved?"
    assert trace.expected_answer == "Toni Morrison"
    assert trace.chunks == ["Beloved is a 1987 novel by Toni Morrison."]
    assert trace.generated_answer == "Toni Morrison"
    assert trace.id == ""  # absent optional field defaults


def test_chunks_as_plain_strings():
    raw = {
        "question": "q",
        "expected_answer": "e",
        "chunks": ["alpha", "beta", "gamma"],
        "generated_answer": "g",
    }
    trace = Trace.from_raw(raw)
    assert trace.chunks == ["alpha", "beta", "gamma"]


def test_chunks_as_dicts_are_flattened():
    # Bonus: dict chunks (common in retriever dumps) are reduced to their text.
    raw = {
        "question": "q",
        "expected_answer": "e",
        "contexts": [{"text": "first"}, {"page_content": "second"}],
        "response": "g",
    }
    trace = Trace.from_raw(raw)
    assert trace.chunks == ["first", "second"]


def test_missing_required_field_raises():
    raw = {
        "question": "q",
        "expected_answer": "e",
        "chunks": ["c"],
        # no generated_answer / response / answer / ...
    }
    with pytest.raises(ValueError, match="missing required field 'generated_answer'"):
        Trace.from_raw(raw)


def test_scored_chunks_from_raw_preserves_scores():
    from ragdx.models import scored_chunks_from_raw

    raw = {
        "question": "q",
        "expected_answer": "e",
        "retrieved_chunks": [
            {"text": "first", "score": 0.9},
            {"text": "second", "score": 0.3},
        ],
        "generated_answer": "g",
    }
    scored = scored_chunks_from_raw(raw)
    assert [(c.text, c.score, c.index) for c in scored] == [
        ("first", 0.9, 0),
        ("second", 0.3, 1),
    ]


def test_scored_chunks_from_raw_empty_without_scores():
    from ragdx.models import scored_chunks_from_raw

    # Plain-string chunks have no scores -> fall back to empty (report uses text).
    raw = {"question": "q", "expected_answer": "e", "chunks": ["a", "b"], "generated_answer": "g"}
    assert scored_chunks_from_raw(raw) == []


def test_scored_chunks_all_or_nothing():
    from ragdx.models import scored_chunks_from_raw

    # If any chunk lacks a score, return [] so indices stay aligned.
    raw = {
        "question": "q",
        "expected_answer": "e",
        "retrieved_chunks": [{"text": "first", "score": 0.9}, {"text": "second"}],
        "generated_answer": "g",
    }
    assert scored_chunks_from_raw(raw) == []
