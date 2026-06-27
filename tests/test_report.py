"""Tests for report rendering and exporters (no LLM calls)."""

from __future__ import annotations

import json

from rich.console import Console

from ragdx.models import Judgment, RetrievedChunk, Result, Trace, Verdict
from ragdx.report import print_report, to_json, to_markdown

SUMMARY = {
    "counts": {v.value: 0 for v in Verdict},
    "total": 1,
    "failures": 1,
    "retrieval_side": 1,
    "generation_side": 0,
    "errors": 0,
    "headline": "1 of 1 failures are retrieval-side — your retriever is the bottleneck, not your model.",
}


def sample_result() -> Result:
    return Result(
        trace=Trace(
            id="r1",
            question="What is the capital of France?",
            expected_answer="Paris",
            chunks=["France's capital is Paris."],
            generated_answer="Lyon",
        ),
        judgment=Judgment(
            reachable=True,
            reachable_chunk=1,
            faithful=True,
            correct=False,
            complete=False,
            rationale="The chunk says Paris but the answer says Lyon.",
        ),
        verdict=Verdict.RETRIEVAL_NOISE,
        retrieved=[RetrievedChunk(text="France's capital is Paris.", score=0.87, index=0)],
    )


def test_to_json_includes_scores_and_fault_stage():
    data = json.loads(to_json([sample_result()], SUMMARY))
    assert data["summary"]["headline"].startswith("1 of 1")
    r0 = data["results"][0]
    assert r0["verdict"] == "retrieval_noise"
    assert r0["fault_stage"] == "retrieval"
    assert r0["chunks"][0]["score"] == 0.87
    assert r0["chunks"][0]["holds_answer"] is True


def test_to_markdown_has_sections_and_scores():
    md = to_markdown([sample_result()], SUMMARY)
    assert "# ragdx diagnosis" in md
    assert "retrieval_noise" in md
    assert "0.87" in md
    assert "holds the answer" in md


def test_print_report_renders_key_facts():
    console = Console(record=True, width=100)
    print_report([sample_result()], SUMMARY, console)
    text = console.export_text()
    assert "Retrieval noise" in text  # verdict label
    assert "Paris" in text  # chunk / expected
    assert "holds the answer" in text  # reachable_chunk marker
    assert "retriever is the bottleneck" in text  # headline


def test_print_report_falls_back_to_plain_chunks_without_scores():
    r = sample_result()
    r.retrieved = []  # no scored chunks (eval path)
    console = Console(record=True, width=100)
    print_report([r], SUMMARY, console)
    text = console.export_text()
    assert "France's capital is Paris." in text
