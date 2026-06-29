"""Tests for the test-set generator. `chat` is monkeypatched — no network."""

from __future__ import annotations

import json

import pytest

import ragdx.testgen as testgen
from ragdx.testgen import generate_test_set


def _reply(cases):
    return json.dumps({"cases": cases})


def test_returns_wellformed_pairs(monkeypatch):
    monkeypatch.setattr(
        testgen,
        "chat",
        lambda p, s=None, max_tokens=None: _reply(
            [
                {"question": "q1", "expected_answer": "a1", "answerable": True},
                {"question": "q2", "expected_answer": "a2", "answerable": True},
            ]
        ),
    )
    cases = generate_test_set("some docs", n=2, n_unanswerable=0)
    assert len(cases) == 2
    for c in cases:
        assert isinstance(c["question"], str) and c["question"]
        assert isinstance(c["expected_answer"], str) and c["expected_answer"]


def test_includes_unanswerable_cases(monkeypatch):
    monkeypatch.setattr(
        testgen,
        "chat",
        lambda p, s=None, max_tokens=None: _reply(
            [
                {"question": "covered?", "expected_answer": "yes", "answerable": True},
                {
                    "question": "gym membership?",
                    "expected_answer": "Not covered by the provided documents.",
                    "answerable": False,
                },
            ]
        ),
    )
    cases = generate_test_set("some docs", n=1, n_unanswerable=1)
    unanswerable = [c for c in cases if c.get("answerable") is False]
    assert len(unanswerable) == 1
    assert "Not covered" in unanswerable[0]["expected_answer"]


def test_requested_counts_reach_the_prompt(monkeypatch):
    captured = {}

    def fake(prompt, settings=None, max_tokens=None):
        captured["prompt"] = prompt
        return _reply([{"question": "q", "expected_answer": "a"}])

    monkeypatch.setattr(testgen, "chat", fake)
    generate_test_set("some docs", n=7, n_unanswerable=3)
    # the n/n_unanswerable placeholders were filled (no stray "{n}" left)
    assert "7 questions" in captured["prompt"]
    assert "3 questions" in captured["prompt"]
    assert "{n}" not in captured["prompt"] and "{n_unanswerable}" not in captured["prompt"]


def test_filters_malformed_cases(monkeypatch):
    monkeypatch.setattr(
        testgen,
        "chat",
        lambda p, s=None, max_tokens=None: _reply(
            [
                {"question": "good", "expected_answer": "a"},
                {"question": "", "expected_answer": "a"},   # empty question -> drop
                {"question": "noexp"},                       # missing expected -> drop
                "not a dict",                                # wrong type -> drop
            ]
        ),
    )
    cases = generate_test_set("some docs")
    assert [c["question"] for c in cases] == ["good"]


def test_tolerates_fenced_json(monkeypatch):
    monkeypatch.setattr(
        testgen,
        "chat",
        lambda p, s=None, max_tokens=None: "```json\n" + _reply([{"question": "q", "expected_answer": "a"}]) + "\n```",
    )
    assert generate_test_set("some docs")[0]["question"] == "q"


def test_tolerates_prose_around_fenced_json(monkeypatch):
    # Free models often add commentary AND fences around the JSON.
    reply = (
        "Sure! Here is the evaluation test set you asked for:\n\n"
        "```json\n" + _reply([{"question": "q", "expected_answer": "a"}]) + "\n```\n\n"
        "Let me know if you'd like more questions."
    )
    monkeypatch.setattr(testgen, "chat", lambda p, s=None, max_tokens=None: reply)
    assert generate_test_set("some docs")[0]["question"] == "q"


def test_tolerates_bare_json_array(monkeypatch):
    # Model returns a top-level array (no {"cases": ...} wrapper) — accept it.
    array = json.dumps([{"question": "q", "expected_answer": "a", "answerable": True}])
    monkeypatch.setattr(testgen, "chat", lambda p, s=None, max_tokens=None: "Here you go:\n" + array)
    cases = generate_test_set("some docs", n=1, n_unanswerable=0)
    assert cases[0] == {"question": "q", "expected_answer": "a", "answerable": True}


def test_accepts_alternate_top_level_key(monkeypatch):
    # Model nests the cases under a different key than "cases".
    payload = json.dumps({"test_set": [{"question": "q", "expected_answer": "a"}]})
    monkeypatch.setattr(testgen, "chat", lambda p, s=None, max_tokens=None: payload)
    assert generate_test_set("some docs")[0]["question"] == "q"


def test_accepts_answerable_unanswerable_split(monkeypatch):
    # Model splits the set into separate answerable/unanswerable arrays.
    payload = json.dumps(
        {
            "answerable": [{"question": "q1", "expected_answer": "a", "answerable": True}],
            "unanswerable": [
                {"question": "q2", "expected_answer": "Not covered.", "answerable": False}
            ],
        }
    )
    monkeypatch.setattr(testgen, "chat", lambda p, s=None, max_tokens=None: payload)
    cases = generate_test_set("some docs", n=1, n_unanswerable=1)
    assert {c["question"] for c in cases} == {"q1", "q2"}


def test_extracts_json_after_reasoning_prose(monkeypatch):
    # Reasoning model emits chain-of-thought (with incidental brackets) THEN the JSON.
    reply = (
        "We need to produce JSON with cases [4 answerable, 1 unanswerable].\n"
        "Potential questions: {accuracy, threshold}. Now produce the JSON:\n"
        + _reply([{"question": "real", "expected_answer": "a"}])
    )
    monkeypatch.setattr(testgen, "chat", lambda p, s=None, max_tokens=None: reply)
    assert generate_test_set("some docs")[0]["question"] == "real"


def test_retries_then_succeeds(monkeypatch):
    # First two replies are unparseable; the third parses -> success within 5 tries.
    replies = iter(
        [
            "I cannot produce JSON for that.",
            "```\nnot json either\n```",
            _reply([{"question": "q", "expected_answer": "a"}]),
        ]
    )
    monkeypatch.setattr(testgen, "chat", lambda p, s=None, max_tokens=None: next(replies))
    assert generate_test_set("some docs")[0]["question"] == "q"


def test_unparseable_surfaces_raw_output(monkeypatch):
    # After all attempts fail, the raw model output is surfaced in the error.
    monkeypatch.setattr(testgen, "chat", lambda p, s=None, max_tokens=None: "Sorry, I really can't.")
    with pytest.raises(ValueError, match="Sorry, I really can't"):
        generate_test_set("some docs")


def test_final_attempt_uses_strict_suffix(monkeypatch):
    prompts = []

    def fake(prompt, settings=None, max_tokens=None):
        prompts.append(prompt)
        return "no json here"  # always fails, exhausting all attempts

    monkeypatch.setattr(testgen, "chat", fake)
    with pytest.raises(ValueError):
        generate_test_set("some docs")
    assert len(prompts) == testgen._MAX_JSON_ATTEMPTS
    assert testgen._STRICT_JSON_SUFFIX in prompts[-1]
    assert testgen._STRICT_JSON_SUFFIX not in prompts[0]


def test_salvages_truncated_json(monkeypatch):
    # The wrapper array never closes (cut off at the token limit) and the final
    # case is half-written — the complete cases that arrived are still recovered.
    truncated = (
        '{"cases": [\n'
        '  {"question": "q1", "expected_answer": "a1", "answerable": true},\n'
        '  {"question": "q2", "expected_answer": "a2", "answerable": true},\n'
        '  {"question": "q3", "expected_answer": "answ'
    )
    monkeypatch.setattr(testgen, "chat", lambda p, s=None, max_tokens=None: truncated)
    cases = generate_test_set("some docs", n=10, n_unanswerable=2)
    assert [c["question"] for c in cases] == ["q1", "q2"]


def test_generation_requests_large_token_budget(monkeypatch):
    seen = {}

    def fake(prompt, settings=None, max_tokens=None):
        seen["max_tokens"] = max_tokens
        return _reply([{"question": "q", "expected_answer": "a"}])

    monkeypatch.setattr(testgen, "chat", fake)
    generate_test_set("some docs")
    assert seen["max_tokens"] == testgen._GEN_MAX_TOKENS


def test_no_usable_cases_raises(monkeypatch):
    monkeypatch.setattr(testgen, "chat", lambda p, s=None, max_tokens=None: _reply([]))
    with pytest.raises(ValueError, match="no usable cases"):
        generate_test_set("some docs")


def test_dedupes_repeated_questions(monkeypatch):
    # A looping model echoes the same question many times -> collapse to one.
    repeated = [
        {"question": "How many vacation days?", "expected_answer": "20", "answerable": True}
        for _ in range(40)
    ]
    monkeypatch.setattr(testgen, "chat", lambda p, s=None, max_tokens=None: _reply(repeated))
    cases = generate_test_set("some docs", n=10, n_unanswerable=0)
    assert len(cases) == 1


def test_caps_unique_questions_to_requested_counts(monkeypatch):
    # More unique questions than requested -> cap to n (answerable) + n_unanswerable,
    # capped independently so probes are not crowded out.
    answerable = [
        {"question": f"answerable-{i}", "expected_answer": "a", "answerable": True}
        for i in range(30)
    ]
    unanswerable = [
        {"question": f"probe-{i}", "expected_answer": "Not covered.", "answerable": False}
        for i in range(30)
    ]
    monkeypatch.setattr(testgen, "chat", lambda p, s=None, max_tokens=None: _reply(answerable + unanswerable))
    cases = generate_test_set("some docs", n=5, n_unanswerable=2)

    questions = [c["question"] for c in cases]
    assert len(questions) == len(set(questions))  # no duplicates
    assert sum(1 for c in cases if c.get("answerable") is not False) == 5
    assert sum(1 for c in cases if c.get("answerable") is False) == 2
    assert len(cases) == 7


def test_empty_documents_raises():
    with pytest.raises(ValueError, match="No document text"):
        generate_test_set("   ")


def test_reads_documents_from_file(tmp_path, monkeypatch):
    f = tmp_path / "docs.txt"
    f.write_text("Vacation is 20 days per year.", encoding="utf-8")
    captured = {}

    def fake(prompt, settings=None, max_tokens=None):
        captured["prompt"] = prompt
        return _reply([{"question": "q", "expected_answer": "a"}])

    monkeypatch.setattr(testgen, "chat", fake)
    generate_test_set(f)
    assert "Vacation is 20 days per year." in captured["prompt"]


def test_documents_from_list_of_chunks(monkeypatch):
    captured = {}

    def fake(prompt, settings=None, max_tokens=None):
        captured["prompt"] = prompt
        return _reply([{"question": "q", "expected_answer": "a"}])

    monkeypatch.setattr(testgen, "chat", fake)
    generate_test_set(["first chunk", "second chunk"])
    assert "first chunk" in captured["prompt"] and "second chunk" in captured["prompt"]
