"""Orchestration: diagnose batches of traces, run a live RAG pipeline, summarize.

`run_traces` diagnoses pre-existing traces; `run_live` builds answers from a
knowledge base first, then diagnoses them. Both run with bounded concurrency,
preserve input order, and never let one bad item crash the batch — failures
become `Result`s with `verdict == Verdict.ERROR`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Sequence, TypeVar

from ragdx import judge
from ragdx.judge import number_chunks
from ragdx.llm import chat
from ragdx.models import (
    CAPTURE_ERROR_PREFIX,
    Judgment,
    Result,
    Trace,
    Verdict,
    scored_chunks_from_raw,
)
from ragdx.retrieval import Retriever
from ragdx.verdict import compute_verdict

_MAX_WORKERS = 4

# Vanilla RAG generation prompt for the live path (the "system under test").
RAG_PROMPT = (
    "Answer the question using only the context below. "
    "If the answer is not in the context, say you don't know.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n\n"
    "Answer:"
)

T = TypeVar("T")


def _map_ordered(
    items: Sequence[T], worker: Callable[[T], Result], max_workers: int = _MAX_WORKERS
) -> list[Result]:
    """Run `worker` over `items` concurrently, returning results in input order."""
    if not items:
        return []
    results: list[Result | None] = [None] * len(items)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_to_index = {
            pool.submit(worker, item): i for i, item in enumerate(items)
        }
        for future in as_completed(future_to_index):
            results[future_to_index[future]] = future.result()
    return [r for r in results if r is not None]


def _error_result(trace: Trace, message: str) -> Result:
    """A Result that records a failure without raising, for the never-crash path."""
    judgment = Judgment(
        reachable=False,
        faithful=False,
        correct=False,
        complete=False,
        rationale=message,
    )
    return Result(trace=trace, judgment=judgment, verdict=Verdict.ERROR)


def _is_capture_error(answer: str) -> bool:
    """True if `answer` is the capture sentinel (endpoint 5xx, timeout, ...).

    Whitespace- and None-safe so the marker is recognized even if a layer pads it.
    """
    return (answer or "").lstrip().startswith(CAPTURE_ERROR_PREFIX)


def _diagnose_trace(trace: Trace) -> Result:
    """Diagnose one trace; convert any exception into an error Result."""
    # A capture failure is a sentinel, not a real RAG answer. Route ANY such trace
    # straight to ERROR — regardless of how many chunks were (or weren't) retrieved
    # — BEFORE the judge runs, so an empty trace is never misread as retrieval_miss.
    if _is_capture_error(trace.generated_answer):
        return _error_result(trace, f"capture failed: {trace.generated_answer.strip()}")
    try:
        judgment = judge.diagnose(trace)
        return Result(trace=trace, judgment=judgment, verdict=compute_verdict(judgment))
    except Exception as exc:  # noqa: BLE001 - batch must never crash
        return _error_result(trace, f"diagnosis error: {exc}")


def run_traces(traces: list[Trace]) -> list[Result]:
    """Diagnose pre-existing traces concurrently, preserving order."""
    return _map_ordered(traces, _diagnose_trace)


def run_trace_dicts(raw_traces: list[dict]) -> list[Result]:
    """Diagnose raw trace dicts: normalize via `Trace.from_raw`, diagnose, and
    re-attach any scored chunks so the report can show retrieval scores.

    The single entry point used by both the CLI (`ragdx eval`) and the web UI.
    Raises `ValueError` (from `Trace.from_raw`) if a trace is missing a required
    field — callers surface that to the user.
    """
    traces = [Trace.from_raw(raw) for raw in raw_traces]
    scored = [scored_chunks_from_raw(raw) for raw in raw_traces]
    results = run_traces(traces)
    for result, chunks in zip(results, scored):
        if chunks:
            result.retrieved = chunks
    return results


def _generate(question: str, chunks: list[str]) -> str:
    """Vanilla RAG generation: answer the question from the numbered chunks."""
    prompt = RAG_PROMPT.format(context=number_chunks(chunks), question=question)
    return chat(prompt).strip()


def run_live(
    kb: str, cases: list[tuple[str, str]], k: int = 3
) -> list[Result]:
    """Retrieve, generate, and diagnose each (question, expected) case.

    Builds one Retriever over `kb`, then for each case retrieves the top-`k`
    chunks, generates an answer with a vanilla RAG prompt, and diagnoses the
    resulting trace. Errors anywhere become error Results.
    """
    retriever = Retriever(kb)

    def worker(case: tuple[str, str]) -> Result:
        question, expected = case
        retrieved = []
        try:
            retrieved = retriever.retrieve(question, k)
            chunks = [rc.text for rc in retrieved]
            answer = _generate(question, chunks)
            trace = Trace(
                question=question,
                expected_answer=expected,
                chunks=chunks,
                generated_answer=answer,
            )
        except Exception as exc:  # noqa: BLE001 - batch must never crash
            trace = Trace(
                question=question, expected_answer=expected, generated_answer=""
            )
            result = _error_result(trace, f"live generation error: {exc}")
            result.retrieved = retrieved
            return result
        result = _diagnose_trace(trace)
        result.retrieved = retrieved  # keep scores for the report
        return result

    return _map_ordered(cases, worker)


# Verdicts grouped by where the fix lives.
#
# `incomplete` is deliberately counted as RETRIEVAL-SIDE, not reported
# separately: its stage is "depth" and its fix is to increase retrieval depth
# (raise top-k / retrieve more), so the lever is the retriever, not the model.
# This matches verdict.fault_stage(), which also maps depth -> "retrieval".
# (healthy and error are neither retrieval- nor generation-side.)
_RETRIEVAL_SIDE = (Verdict.RETRIEVAL_MISS, Verdict.RETRIEVAL_NOISE, Verdict.INCOMPLETE)
_GENERATION_SIDE = (Verdict.GENERATION_FAILURE,)


def summarize(results: list[Result]) -> dict:
    """Aggregate results into counts and a single plain-language headline."""
    counts = {v.value: 0 for v in Verdict}
    for r in results:
        counts[r.verdict.value] += 1

    # retrieval_side includes `incomplete` (a retrieval-depth problem); see the
    # _RETRIEVAL_SIDE definition above for why it is grouped here, not separate.
    retrieval_side = sum(counts[v.value] for v in _RETRIEVAL_SIDE)
    generation_side = sum(counts[v.value] for v in _GENERATION_SIDE)
    failures = retrieval_side + generation_side

    if failures == 0:
        headline = "All clear — no failures."
    elif retrieval_side >= generation_side:
        headline = (
            f"{retrieval_side} of {failures} failures are retrieval-side — "
            "your retriever is the bottleneck, not your model."
        )
    else:
        headline = (
            f"{generation_side} of {failures} failures are generation-side — "
            "your model is the bottleneck, not your retriever."
        )

    return {
        "counts": counts,
        "total": len(results),
        "failures": failures,
        "retrieval_side": retrieval_side,
        "generation_side": generation_side,
        "errors": counts[Verdict.ERROR.value],
        "headline": headline,
    }
