"""Tests for the orchestration layer. LLM calls are monkeypatched."""

from __future__ import annotations

import pytest

import ragdx.pipeline as pipeline
from ragdx.models import CAPTURE_ERROR_PREFIX, Judgment, Result, Trace, Verdict
from ragdx.pipeline import run_live, run_trace_dicts, run_traces, summarize


def trace(i: int) -> Trace:
    return Trace(
        id=str(i),
        question=f"q{i}",
        expected_answer="e",
        chunks=["c"],
        generated_answer="g",
    )


def healthy_judgment() -> Judgment:
    return Judgment(reachable=True, faithful=True, correct=True, complete=True)


def test_run_traces_preserves_order(monkeypatch):
    # diagnose echoes the trace id into rationale so we can check ordering.
    def fake_diagnose(t: Trace) -> Judgment:
        j = healthy_judgment()
        j.rationale = t.id
        return j

    monkeypatch.setattr(pipeline.judge, "diagnose", fake_diagnose)
    results = run_traces([trace(i) for i in range(10)])
    assert [r.judgment.rationale for r in results] == [str(i) for i in range(10)]
    assert all(r.verdict is Verdict.HEALTHY for r in results)


def test_run_traces_never_crashes_on_exception(monkeypatch):
    def boom(t: Trace) -> Judgment:
        if t.id == "1":
            raise RuntimeError("judge exploded")
        return healthy_judgment()

    monkeypatch.setattr(pipeline.judge, "diagnose", boom)
    results = run_traces([trace(0), trace(1), trace(2)])

    assert results[0].verdict is Verdict.HEALTHY
    assert results[1].verdict is Verdict.ERROR
    assert "judge exploded" in results[1].judgment.rationale
    assert results[2].verdict is Verdict.HEALTHY


def test_run_live_retrieves_generates_and_diagnoses(monkeypatch):
    kb = "Paris is the capital of France.\n\nBerlin is the capital of Germany."

    # Stub generation (chat) and diagnosis.
    monkeypatch.setattr(pipeline, "chat", lambda prompt: "Paris")

    captured: dict = {}

    def fake_diagnose(t: Trace) -> Judgment:
        captured["chunks"] = t.chunks
        captured["answer"] = t.generated_answer
        return healthy_judgment()

    monkeypatch.setattr(pipeline.judge, "diagnose", fake_diagnose)

    results = run_live(kb, [("What is the capital of France?", "Paris")], k=1)
    assert len(results) == 1
    assert results[0].verdict is Verdict.HEALTHY
    assert captured["answer"] == "Paris"
    assert any("Paris" in c for c in captured["chunks"])  # retrieval fed the trace


def test_run_live_generation_error_becomes_error_result(monkeypatch):
    def boom(prompt: str) -> str:
        raise RuntimeError("endpoint down")

    monkeypatch.setattr(pipeline, "chat", boom)
    results = run_live("some kb text", [("q", "e")], k=1)
    assert results[0].verdict is Verdict.ERROR
    assert "endpoint down" in results[0].judgment.rationale


def _result(verdict: Verdict) -> Result:
    return Result(trace=trace(0), judgment=healthy_judgment(), verdict=verdict)


def test_summarize_retrieval_side_headline():
    results = [
        _result(Verdict.RETRIEVAL_MISS),
        _result(Verdict.RETRIEVAL_NOISE),
        _result(Verdict.INCOMPLETE),
        _result(Verdict.GENERATION_FAILURE),
        _result(Verdict.HEALTHY),
    ]
    s = summarize(results)
    assert s["total"] == 5
    assert s["retrieval_side"] == 3
    assert s["generation_side"] == 1
    assert s["failures"] == 4
    assert "3 of 4 failures are retrieval-side" in s["headline"]


def test_summarize_generation_side_headline():
    results = [
        _result(Verdict.GENERATION_FAILURE),
        _result(Verdict.GENERATION_FAILURE),
        _result(Verdict.RETRIEVAL_MISS),
    ]
    s = summarize(results)
    assert "2 of 3 failures are generation-side" in s["headline"]


def test_summarize_all_clear():
    results = [_result(Verdict.HEALTHY), _result(Verdict.HEALTHY)]
    s = summarize(results)
    assert s["failures"] == 0
    assert s["headline"] == "All clear — no failures."


def test_summarize_counts_errors_separately():
    results = [_result(Verdict.ERROR), _result(Verdict.HEALTHY)]
    s = summarize(results)
    assert s["errors"] == 1
    assert s["failures"] == 0  # errors are not counted as retrieval/generation failures


def test_capture_error_answer_routes_to_error_not_retrieval_miss(monkeypatch):
    # A failed endpoint call is recorded as a sentinel answer with no chunks. It
    # must become ERROR (excluded from failure counts), never retrieval_miss — and
    # the judge must not even be invoked on it.
    def must_not_run(t: Trace) -> Judgment:
        raise AssertionError("judge should not run on a capture-error trace")

    monkeypatch.setattr(pipeline.judge, "diagnose", must_not_run)
    raw = [
        {
            "question": "What is the gym stipend?",
            "expected_answer": "Not covered",
            "retrieved_chunks": [],
            "generated_answer": f"{CAPTURE_ERROR_PREFIX} HTTPError: 502 Bad Gateway",
        }
    ]
    results = run_trace_dicts(raw)
    assert results[0].verdict is Verdict.ERROR
    s = summarize(results)
    assert s["errors"] == 1
    assert s["failures"] == 0
    assert s["counts"]["retrieval_miss"] == 0


def test_all_capture_error_traces_route_to_error_regardless_of_chunks(monkeypatch):
    # EVERY trace whose answer starts with the sentinel must become ERROR — whether
    # it has 0 chunks (retrieve failed) or chunks present (generate failed after a
    # successful retrieve) — and the judge must never see any of them. Real answers
    # are unaffected.
    def judge_only_real(t: Trace) -> Judgment:
        assert not t.generated_answer.lstrip().startswith(CAPTURE_ERROR_PREFIX), (
            "judge ran on a capture-error trace"
        )
        return healthy_judgment()

    monkeypatch.setattr(pipeline.judge, "diagnose", judge_only_real)
    raw = [
        {  # 0 chunks (retrieve 502'd)
            "question": "q0", "expected_answer": "e", "retrieved_chunks": [],
            "generated_answer": f"{CAPTURE_ERROR_PREFIX} HTTPError: 502 Bad Gateway",
        },
        {  # chunks PRESENT (retrieve ok, generate 500'd) — still a capture error
            "question": "q1", "expected_answer": "e",
            "retrieved_chunks": [{"text": "a relevant chunk", "score": 0.91}],
            "generated_answer": f"{CAPTURE_ERROR_PREFIX} HTTPError: 500 Server Error",
        },
        {  # a real answer — unaffected
            "question": "q2", "expected_answer": "e",
            "retrieved_chunks": [{"text": "c", "score": 0.5}], "generated_answer": "a real answer",
        },
    ]
    results = run_trace_dicts(raw)
    assert [r.verdict.value for r in results] == ["error", "error", "healthy"]
    s = summarize(results)
    assert s["errors"] == 2
    assert s["counts"]["retrieval_miss"] == 0


def test_run_trace_dicts_attaches_scores_and_preserves_order(monkeypatch):
    monkeypatch.setattr(pipeline.judge, "diagnose", lambda t: healthy_judgment())
    raw = [
        {
            "id": str(i),
            "question": f"q{i}",
            "expected_answer": "e",
            "retrieved_chunks": [{"text": f"chunk-{i}", "score": 0.5 + i / 10}],
            "generated_answer": "g",
        }
        for i in range(3)
    ]
    results = run_trace_dicts(raw)
    assert [r.trace.id for r in results] == ["0", "1", "2"]  # order preserved
    # Scores from retrieved_chunks are carried onto the Result for the report.
    assert results[0].retrieved[0].text == "chunk-0"
    assert results[0].retrieved[0].score == 0.5


def test_run_trace_dicts_bubbles_invalid_trace(monkeypatch):
    monkeypatch.setattr(pipeline.judge, "diagnose", lambda t: healthy_judgment())
    with pytest.raises(ValueError, match="missing required field"):
        run_trace_dicts([{"question": "q", "expected_answer": "e"}])  # no generated_answer
