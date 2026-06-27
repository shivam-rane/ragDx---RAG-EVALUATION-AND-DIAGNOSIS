"""Deterministic verdict tree over a Judgment, plus presentation metadata.

`compute_verdict` is pure and total: every Judgment maps to exactly one Verdict.
Order matters — the first failing check wins, so each failure is localized to a
single stage.
"""

from __future__ import annotations

from dataclasses import dataclass

from ragdx.models import Judgment, Verdict


def compute_verdict(j: Judgment) -> Verdict:
    """Localize a Judgment to one Verdict. Check order is significant."""
    if not j.reachable:
        return Verdict.RETRIEVAL_MISS
    elif not j.faithful:
        return Verdict.GENERATION_FAILURE
    elif not j.correct:
        return Verdict.RETRIEVAL_NOISE
    elif not j.complete:
        return Verdict.INCOMPLETE
    else:
        return Verdict.HEALTHY


def fault_stage(verdict: Verdict) -> str | None:
    """Which pipeline node carries the fault: 'retrieval', 'generation', or None.

    The ``depth`` stage (incomplete) is a retrieval-depth problem, so it maps to
    'retrieval'; healthy/error map to None.
    """
    stage = VERDICT_META[verdict].stage
    if stage in ("retrieval", "depth"):
        return "retrieval"
    if stage == "generation":
        return "generation"
    return None


@dataclass(frozen=True)
class VerdictMeta:
    """How to present a Verdict: label, stage, color, lead-in, and the fix."""

    label: str
    stage: str  # "retrieval" | "generation" | "depth" | "none"
    color: str  # hex
    lead: str  # one-line explanation of what happened
    fix: str  # the concrete action to take


VERDICT_META: dict[Verdict, VerdictMeta] = {
    Verdict.RETRIEVAL_MISS: VerdictMeta(
        label="Retrieval miss",
        stage="retrieval",
        color="#e5484d",
        lead="The information needed for the expected answer is in no retrieved chunk.",
        fix="Fix retrieval: chunking, embeddings, or top-k. Prompt/model changes won't help.",
    ),
    Verdict.RETRIEVAL_NOISE: VerdictMeta(
        label="Retrieval noise",
        stage="retrieval",
        color="#f76b15",
        lead="The needed info was retrieved, but the answer is wrong — likely distracted by irrelevant chunks.",
        fix="Fix ranking: add a reranker or relevance filter.",
    ),
    Verdict.GENERATION_FAILURE: VerdictMeta(
        label="Generation failure",
        stage="generation",
        color="#8e4ec6",
        lead="The chunks support an answer, but the generation isn't grounded — it contradicts or invents facts.",
        fix="Fix generation: tighten the prompt or change the model.",
    ),
    Verdict.INCOMPLETE: VerdictMeta(
        label="Incomplete",
        stage="depth",
        color="#ffb224",
        lead="The answer is correct but partial — it misses part of what the question asks.",
        fix="Increase retrieval depth (top-k) or prompt for full coverage.",
    ),
    Verdict.HEALTHY: VerdictMeta(
        label="Healthy",
        stage="none",
        color="#30a46c",
        lead="Reachable, faithful, correct, and complete.",
        fix="Nothing to fix.",
    ),
    Verdict.ERROR: VerdictMeta(
        label="Error",
        stage="error",
        color="#6e6e6e",
        lead="Diagnosis could not be produced for this trace.",
        fix="Re-run; check the endpoint, model, or input.",
    ),
}
