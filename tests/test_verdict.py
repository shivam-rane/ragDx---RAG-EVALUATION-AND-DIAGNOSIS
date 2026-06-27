"""Tests for the verdict tree — pure, hand-built Judgments, no LLM calls."""

from __future__ import annotations

from ragdx.models import Judgment, Verdict
from ragdx.verdict import VERDICT_META, compute_verdict


def judgment(
    *,
    reachable: bool = True,
    faithful: bool = True,
    correct: bool = True,
    complete: bool = True,
) -> Judgment:
    """A Judgment that is healthy by default; flip one flag per test."""
    return Judgment(
        reachable=reachable,
        faithful=faithful,
        correct=correct,
        complete=complete,
    )


def test_retrieval_miss_when_not_reachable():
    # Earliest check wins even if everything downstream is also false.
    j = judgment(reachable=False, faithful=False, correct=False, complete=False)
    assert compute_verdict(j) is Verdict.RETRIEVAL_MISS


def test_generation_failure_when_reachable_but_not_faithful():
    j = judgment(reachable=True, faithful=False, correct=False, complete=False)
    assert compute_verdict(j) is Verdict.GENERATION_FAILURE


def test_retrieval_noise_when_faithful_but_not_correct():
    j = judgment(reachable=True, faithful=True, correct=False, complete=False)
    assert compute_verdict(j) is Verdict.RETRIEVAL_NOISE


def test_incomplete_when_correct_but_not_complete():
    j = judgment(reachable=True, faithful=True, correct=True, complete=False)
    assert compute_verdict(j) is Verdict.INCOMPLETE


def test_case4_partial_answer_is_incomplete_not_retrieval_noise():
    """Case 4 (parental leave): the chunks support the eligibility part, the
    answer states it correctly, but omits the '12 weeks' part. With
    reachable+faithful+correct true and complete false, the verdict MUST be
    Incomplete — not Retrieval noise (which requires correct=false).
    """
    j = judgment(reachable=True, faithful=True, correct=True, complete=False)
    verdict = compute_verdict(j)
    assert verdict is Verdict.INCOMPLETE
    # Label and tree agree (the symptom that triggered this audit).
    assert VERDICT_META[verdict].label == "Incomplete"
    assert verdict is not Verdict.RETRIEVAL_NOISE


def test_healthy_when_all_true():
    j = judgment()
    assert compute_verdict(j) is Verdict.HEALTHY


def test_verdict_meta_covers_every_verdict():
    assert set(VERDICT_META) == set(Verdict)


def test_verdict_meta_stages_match_spec():
    expected = {
        Verdict.RETRIEVAL_MISS: "retrieval",
        Verdict.RETRIEVAL_NOISE: "retrieval",
        Verdict.GENERATION_FAILURE: "generation",
        Verdict.INCOMPLETE: "depth",
        Verdict.HEALTHY: "none",
        Verdict.ERROR: "error",
    }
    assert {v: VERDICT_META[v].stage for v in Verdict} == expected


def test_verdict_meta_fix_text_is_exact():
    assert (
        VERDICT_META[Verdict.RETRIEVAL_MISS].fix
        == "Fix retrieval: chunking, embeddings, or top-k. Prompt/model changes won't help."
    )
    assert (
        VERDICT_META[Verdict.RETRIEVAL_NOISE].fix
        == "Fix ranking: add a reranker or relevance filter."
    )
    assert (
        VERDICT_META[Verdict.GENERATION_FAILURE].fix
        == "Fix generation: tighten the prompt or change the model."
    )
    assert (
        VERDICT_META[Verdict.INCOMPLETE].fix
        == "Increase retrieval depth (top-k) or prompt for full coverage."
    )
    assert VERDICT_META[Verdict.HEALTHY].fix == "Nothing to fix."
