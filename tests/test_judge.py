"""Tests for judge.diagnose — chat monkeypatched, so offline and deterministic."""

from __future__ import annotations

import ragdx.judge as judge
from ragdx.abstention import is_abstention
from ragdx.judge import build_prompt, number_chunks
from ragdx.models import Trace, Verdict
from ragdx.verdict import compute_verdict


def make_trace() -> Trace:
    return Trace(
        id="t1",
        question="What is the capital of France, and its population?",
        expected_answer="Paris; about 2.1 million.",
        chunks=["France's capital is Paris.", "Paris has ~2.1M residents."],
        generated_answer="The capital is Paris.",
    )


def test_number_chunks_is_one_based():
    assert number_chunks(["a", "b"]) == "[1] a\n\n[2] b"
    assert number_chunks([]) == "(no chunks were retrieved)"


def test_build_prompt_inlines_all_fields():
    prompt = build_prompt(make_trace())
    assert "What is the capital of France" in prompt
    assert "Paris; about 2.1 million." in prompt
    assert "[1] France's capital is Paris." in prompt
    assert "[2] Paris has ~2.1M residents." in prompt
    assert "The capital is Paris." in prompt
    # The literal JSON shape must survive templating intact.
    assert '"reachable": true' in prompt


def test_diagnose_parses_judgment(monkeypatch):
    reply = (
        '{"reachable": true, "reachable_chunk": 2, "faithful": true, '
        '"faithful_chunk": 1, "correct": true, "complete": false, '
        '"missing": "population", "rationale": "Answer omits the population from [2]."}'
    )
    monkeypatch.setattr(judge, "chat", lambda prompt: reply)

    j = judge.diagnose(make_trace())
    assert j.reachable is True
    assert j.reachable_chunk == 2
    assert j.complete is False
    assert j.missing == "population"


def test_diagnose_tolerates_fenced_reply(monkeypatch):
    reply = (
        "```json\n"
        '{"reachable": false, "faithful": false, "correct": false, "complete": false}\n'
        "```"
    )
    monkeypatch.setattr(judge, "chat", lambda prompt: reply)

    j = judge.diagnose(make_trace())
    assert j.reachable is False
    assert j.reachable_chunk is None  # optional field defaults


def abstention_trace(*, reachable_question: bool) -> Trace:
    """A trace whose generated answer is an abstention ('I don't know')."""
    return Trace(
        question="What is the minimum latency of the service?",
        expected_answer="The minimum latency is 5.0 ms.",
        chunks=["The service exposes a REST API over HTTPS."]
        + (["Minimum latency is 5.0 ms."] if reachable_question else []),
        generated_answer="I don't know based on the provided context.",
    )


def _vacuous_reply(reachable: bool) -> str:
    """What a model often returns for an abstention: faithful/correct vacuously
    true (no claims to contradict), with reachable reflecting the chunks."""
    return (
        f'{{"reachable": {str(reachable).lower()}, "faithful": true, '
        '"correct": true, "complete": true, "rationale": "no claims asserted"}'
    )


def test_abstention_with_info_absent_is_retrieval_miss(monkeypatch):
    # Info in no chunk + the RAG abstained: reachable=false (checked first)
    # localizes it to a retrieval miss. An abstention invents nothing, so it is
    # never a generation_failure.
    monkeypatch.setattr(judge, "chat", lambda prompt: _vacuous_reply(reachable=False))

    j = judge.diagnose(abstention_trace(reachable_question=False))
    verdict = compute_verdict(j)
    assert verdict is Verdict.RETRIEVAL_MISS
    assert verdict is not Verdict.GENERATION_FAILURE


def test_abstention_with_info_present_is_incomplete(monkeypatch):
    # Info IS in a chunk but the RAG abstained: it owed an answer and gave none.
    # That is the abstention path (incomplete) — NOT generation_failure, which
    # means contradicting or inventing facts. An abstention does neither.
    monkeypatch.setattr(judge, "chat", lambda prompt: _vacuous_reply(reachable=True))

    j = judge.diagnose(abstention_trace(reachable_question=True))
    verdict = compute_verdict(j)
    assert verdict is Verdict.INCOMPLETE
    assert verdict is not Verdict.GENERATION_FAILURE


def test_correct_not_covered_answer_is_healthy(monkeypatch):
    # The question is unanswerable and the EXPECTED answer is itself an
    # abstention ("not covered"). The RAG correctly declined, so this is healthy
    # — not a failure of any stage — even though the judge saw reachable=false.
    monkeypatch.setattr(judge, "chat", lambda prompt: _vacuous_reply(reachable=False))
    trace = Trace(
        question="What is the CEO's annual salary?",
        expected_answer="Not covered by the provided documents.",
        chunks=["Full-time employees accrue 20 vacation days per year."],
        generated_answer="That is not covered by the provided documents.",
    )
    assert compute_verdict(judge.diagnose(trace)) is Verdict.HEALTHY


def test_is_abstention_matches_phrasings_without_false_positives():
    # free-text refusals, apostrophe variants, and source-decline phrasings
    assert is_abstention("I don't know.")            # straight apostrophe
    assert is_abstention("I don’t know.")            # curly apostrophe (U+2019)
    assert is_abstention("IDK")
    assert is_abstention("Not covered by the provided documents.")
    assert is_abstention("I cannot answer this from the context.")
    assert is_abstention("That information is not in the provided documents.")
    # real answers that merely contain "not"/"covered" are NOT abstentions
    assert not is_abstention("Dental is not covered by the basic plan.")
    assert not is_abstention("The vacation policy grants 20 days per year.")


def test_abstention_curly_apostrophe_is_detected_and_routed(monkeypatch):
    # A strong model emits a typographic apostrophe in "I don't know". Without
    # apostrophe-folding the guard would miss it and the vacuous complete=false
    # would read as a verdict on a non-answer. With folding the guard fires; with
    # the info present it routes to incomplete — never generation_failure.
    reply = (
        '{"reachable": true, "faithful": true, "correct": true, '
        '"complete": false, "rationale": "no claims asserted"}'
    )
    monkeypatch.setattr(judge, "chat", lambda prompt: reply)
    trace = Trace(
        question="What is the minimum latency of the service?",
        expected_answer="5.0 ms",
        chunks=["Minimum latency is 5.0 ms."],
        generated_answer="I don’t know.",  # curly apostrophe
    )
    verdict = compute_verdict(judge.diagnose(trace))
    assert verdict is Verdict.INCOMPLETE
    assert verdict is not Verdict.GENERATION_FAILURE
