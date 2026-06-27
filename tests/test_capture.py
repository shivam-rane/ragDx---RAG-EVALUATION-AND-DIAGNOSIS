"""Tests for the capture layer. Uses fake retrieve/generate — no network.

(capture_traces / capture_records never call the LLM; only the user's functions.)
"""

from __future__ import annotations

import json
import time

import pytest

from ragdx.capture import (
    CAPTURE_ERROR_PREFIX,
    capture_records,
    capture_traces,
    normalize_chunks,
)
from ragdx.models import Trace

CASES = [
    {"question": "q-alpha", "expected_answer": "a-alpha"},
    {"question": "q-beta", "expected_answer": "a-beta"},
    {"question": "q-gamma", "expected_answer": "a-gamma"},
]


def retrieve_strings(question):
    return [f"{question} chunk 1", f"{question} chunk 2"]


def generate_echo(question, chunks):
    return f"answer({question}) from {len(chunks)} chunks"


# --- object chunks (mimic a framework Document / NodeWithScore) -------------
class FakeDoc:
    def __init__(self, text, score=None):
        self.page_content = text
        if score is not None:
            self.score = score


def test_capture_traces_wellformed():
    traces = capture_traces(CASES, retrieve_strings, generate_echo, k=5)
    assert len(traces) == 3
    assert all(isinstance(t, Trace) for t in traces)
    t0 = traces[0]
    assert t0.question == "q-alpha"
    assert t0.expected_answer == "a-alpha"
    assert t0.chunks == ["q-alpha chunk 1", "q-alpha chunk 2"]
    assert t0.generated_answer == "answer(q-alpha) from 2 chunks"


def test_order_preserved_under_concurrency():
    # Earlier cases sleep longer, so completion order != submission order.
    def slow_retrieve(question):
        idx = int(question.split("-")[1])
        time.sleep((5 - idx) * 0.01)
        return [f"{question} c"]

    cases = [{"question": f"q-{i}", "expected_answer": "e"} for i in range(5)]
    traces = capture_traces(cases, slow_retrieve, generate_echo, max_workers=4)
    assert [t.question for t in traces] == [f"q-{i}" for i in range(5)]


def test_k_caps_retrieved_chunks():
    def retrieve_many(question):
        return [f"c{i}" for i in range(10)]

    traces = capture_traces(CASES[:1], retrieve_many, generate_echo, k=3)
    assert traces[0].chunks == ["c0", "c1", "c2"]


def test_chunk_normalization_strings_and_objects():
    chunks = normalize_chunks(["plain", FakeDoc("doc-text", 0.7), {"text": "d", "score": 0.4}])
    assert [c.text for c in chunks] == ["plain", "doc-text", "d"]
    assert chunks[1].score == 0.7
    assert chunks[2].score == 0.4
    assert chunks[0].score == 0.0  # missing score -> 0.0 in RetrievedChunk form


def test_object_chunks_normalize_into_trace():
    # Object chunks (page_content + score) become the trace's chunk texts...
    def retrieve_objs(question):
        return [FakeDoc("first doc", 0.6), FakeDoc("second doc", 0.5)]

    traces = capture_traces(CASES[:1], retrieve_objs, generate_echo, k=5)
    assert traces[0].chunks == ["first doc", "second doc"]


def test_generate_fn_receives_raw_retrieved_items():
    # generate_fn gets exactly what retrieve_fn returned (top-k), not pre-extracted text.
    seen = {}

    def retrieve_objs(question):
        return [FakeDoc("alpha", 0.9), FakeDoc("beta", 0.1)]

    def capture_generate(question, chunks):
        seen["types"] = [type(c).__name__ for c in chunks]
        seen["texts"] = [c.page_content for c in chunks]
        return "ok"

    capture_traces(CASES[:1], retrieve_objs, capture_generate, k=5)
    assert seen["types"] == ["FakeDoc", "FakeDoc"]  # raw objects, not strings
    assert seen["texts"] == ["alpha", "beta"]


def test_top_k_passed_to_generate_fn():
    def retrieve_many(question):
        return [f"c{i}" for i in range(10)]

    def count_generate(question, chunks):
        return f"got {len(chunks)}"

    traces = capture_traces(CASES[:1], retrieve_many, count_generate, k=3)
    assert traces[0].generated_answer == "got 3"  # generator saw only top-k


def test_records_preserve_scores_when_all_present():
    def retrieve_scored(question):
        return [FakeDoc("first", 0.9), FakeDoc("second", 0.3)]

    records = capture_records(CASES[:1], retrieve_scored, generate_echo, k=5)
    rc = records[0]["retrieved_chunks"]
    assert rc == [{"text": "first", "score": 0.9}, {"text": "second", "score": 0.3}]


def test_records_drop_scores_when_any_missing():
    # One chunk has no score -> emit plain strings (no misleading zeros).
    def retrieve_mixed(question):
        return [FakeDoc("scored", 0.9), FakeDoc("unscored")]

    records = capture_records(CASES[:1], retrieve_mixed, generate_echo, k=5)
    assert records[0]["retrieved_chunks"] == ["scored", "unscored"]


def test_failing_case_is_captured_not_crashed():
    def flaky_generate(question, chunks):
        if question == "q-beta":
            raise RuntimeError("generator boom")
        return generate_echo(question, chunks)

    traces = capture_traces(CASES, retrieve_strings, flaky_generate)
    # The batch completed; order preserved.
    assert [t.question for t in traces] == ["q-alpha", "q-beta", "q-gamma"]
    # The failing case is recorded as an error, not raised.
    assert traces[1].generated_answer.startswith(CAPTURE_ERROR_PREFIX)
    assert "generator boom" in traces[1].generated_answer
    # Its retrieved chunks were still captured (retrieve succeeded).
    assert traces[1].chunks == ["q-beta chunk 1", "q-beta chunk 2"]
    # The healthy cases are unaffected.
    assert traces[0].generated_answer == "answer(q-alpha) from 2 chunks"


def test_retrieve_failure_captured_with_empty_chunks():
    def broken_retrieve(question):
        raise ConnectionError("vector db down")

    traces = capture_traces(CASES[:1], broken_retrieve, generate_echo)
    assert traces[0].chunks == []
    assert traces[0].generated_answer.startswith(CAPTURE_ERROR_PREFIX)


def test_malformed_case_raises():
    with pytest.raises(ValueError, match="missing a 'question'"):
        capture_traces([{"expected_answer": "e"}], retrieve_strings, generate_echo)


def test_cases_from_json_path(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(CASES), encoding="utf-8")
    traces = capture_traces(str(path), retrieve_strings, generate_echo)
    assert [t.question for t in traces] == ["q-alpha", "q-beta", "q-gamma"]


def test_cases_from_jsonl_path(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text("\n".join(json.dumps(c) for c in CASES), encoding="utf-8")
    traces = capture_traces(path, retrieve_strings, generate_echo)
    assert len(traces) == 3


def test_case_field_aliases():
    cases = [{"query": "aliased-q", "reference": "aliased-e"}]
    traces = capture_traces(cases, retrieve_strings, generate_echo)
    assert traces[0].question == "aliased-q"
    assert traces[0].expected_answer == "aliased-e"
