"""Tests for ragdx.llm.extract_json — runs fully offline (no openai import)."""

from __future__ import annotations

import pytest

from ragdx.llm import extract_json


def test_clean_json():
    raw = '{"correct": true, "reason": "matches the reference"}'
    assert extract_json(raw) == {"correct": True, "reason": "matches the reference"}


def test_json_wrapped_in_json_fence():
    raw = '```json\n{"sufficient": false, "reason": "not retrieved"}\n```'
    assert extract_json(raw) == {"sufficient": False, "reason": "not retrieved"}


def test_json_wrapped_in_plain_fence():
    raw = '```\n{"grounded": true}\n```'
    assert extract_json(raw) == {"grounded": True}


def test_json_with_leading_prose():
    raw = (
        "Sure — here is my assessment of the answer:\n"
        '{"correct": false, "reason": "wrong date"}\n'
        "Let me know if you need anything else."
    )
    assert extract_json(raw) == {"correct": False, "reason": "wrong date"}


def test_garbage_raises():
    with pytest.raises(ValueError, match="no JSON object in model response"):
        extract_json("I'm sorry, but I can't help with that request.")


def test_empty_string_raises():
    with pytest.raises(ValueError, match="no JSON object in model response"):
        extract_json("")


def test_malformed_braces_raise():
    # Has braces but isn't valid JSON between them.
    with pytest.raises(ValueError, match="no JSON object in model response"):
        extract_json("result: {not: valid, json here}")


def test_non_object_json_raises():
    # Valid JSON, but a list — not a JSON object.
    with pytest.raises(ValueError, match="no JSON object in model response"):
        extract_json("[1, 2, 3]")
