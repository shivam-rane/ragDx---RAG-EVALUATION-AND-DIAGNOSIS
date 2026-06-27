"""Capture traces from YOUR RAG system so ragdx can diagnose it.

ragdx never owns your vector DB, embeddings, or model. You hand it two callables
— a retriever and a generator — and it drives them over your test cases to
assemble traces, then feeds those into the existing diagnosis pipeline unchanged.

    retrieve_fn(question) -> list[str | dict | object]   # your retriever
    generate_fn(question, chunks) -> str                 # chunks = the top-k items
                                                         # retrieve_fn returned

    traces  = capture_traces(cases, retrieve_fn, generate_fn)        # -> list[Trace]
    results = capture_and_diagnose(cases, retrieve_fn, generate_fn)  # full path

`generate_fn` receives the SAME items `retrieve_fn` returned (sliced to top-k) —
strings, dicts, or framework objects — so your generator can consume them in
whatever shape it produced. Use `chunk_text(item)` to pull text from any of them.

This module only PRODUCES traces; it does not change how they are judged.
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Sequence, Union

from ragdx.models import CAPTURE_ERROR_PREFIX, RetrievedChunk, Trace
from ragdx.pipeline import run_trace_dicts

logger = logging.getLogger("ragdx.capture")

# CAPTURE_ERROR_PREFIX (defined in ragdx.models) is placed in generated_answer
# when a case's retrieve/generate raised, so the batch never crashes and the
# failure stays visible and detectable. Re-exported here for back-compat.
__all__ = ["CAPTURE_ERROR_PREFIX", "capture_records", "capture_traces", "capture_and_diagnose"]

RetrieveFn = Callable[[str], Sequence[object]]
GenerateFn = Callable[[str, list], str]  # chunks: the top-k items retrieve_fn returned
TestCases = Union[str, Path, Sequence[dict]]

_QUESTION_KEYS = ("question", "query", "q")
_EXPECTED_KEYS = (
    "expected_answer", "expected", "reference", "gold_answer", "gold", "ground_truth",
)
_TEXT_ATTRS = ("page_content", "text")
_TEXT_GETTERS = ("get_content", "get_text")
_TEXT_KEYS = ("text", "content", "page_content", "body")


# --------------------------------------------------------------------------
# Chunk normalization — accept strings, dicts, or framework objects
# --------------------------------------------------------------------------


def chunk_text(item: object) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        for key in _TEXT_KEYS:
            value = item.get(key)
            if isinstance(value, str):
                return value
        return str(item)
    for attr in _TEXT_ATTRS:  # LangChain Document.page_content, NodeWithScore.text
        value = getattr(item, attr, None)
        if isinstance(value, str):
            return value
    for getter in _TEXT_GETTERS:  # LlamaIndex node.get_content()
        fn = getattr(item, getter, None)
        if callable(fn):
            try:
                value = fn()
            except Exception:  # noqa: BLE001
                value = None
            if isinstance(value, str):
                return value
    node = getattr(item, "node", None)  # LlamaIndex NodeWithScore -> .node
    if node is not None and node is not item:
        return chunk_text(node)
    return str(item)


def _chunk_score(item: object) -> float | None:
    score = item.get("score") if isinstance(item, dict) else getattr(item, "score", None)
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        return None
    return float(score)


def _pairs(items: Sequence[object], k: int) -> list[tuple[str, float | None]]:
    """Normalize retrieved items to (text, score|None), top-k in given order."""
    return [(chunk_text(it), _chunk_score(it)) for it in list(items)[:k]]


def normalize_chunks(items: Sequence[object], k: int | None = None) -> list[RetrievedChunk]:
    """Public helper: coerce heterogeneous retrieved items into RetrievedChunk.

    Missing scores become 0.0. (For trace assembly, missing scores are instead
    omitted entirely so the report does not show misleading zeros — see
    `capture_records`.)
    """
    pairs = _pairs(items, k if k is not None else len(items))
    return [
        RetrievedChunk(text=text, score=(score if score is not None else 0.0), index=i)
        for i, (text, score) in enumerate(pairs)
    ]


def _retrieved_field(pairs: list[tuple[str, float | None]]) -> list:
    """Build the raw `retrieved_chunks` value, preserving scores only when every
    chunk has one (keeps chunk numbering aligned and avoids fake 0.0 scores)."""
    if pairs and all(score is not None for _, score in pairs):
        return [{"text": text, "score": score} for text, score in pairs]
    return [text for text, _ in pairs]


# --------------------------------------------------------------------------
# Test-case loading
# --------------------------------------------------------------------------


def _load_cases(test_cases: TestCases) -> list[dict]:
    if isinstance(test_cases, (str, Path)):
        path = Path(test_cases)
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".jsonl":
            data = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError(f"{path}: expected a JSON array of cases")
        return data
    return list(test_cases)


def _parse_case(index: int, case: dict) -> tuple[str, str, str]:
    if not isinstance(case, dict):
        raise ValueError(f"case #{index + 1} must be an object, got {type(case).__name__}")
    question = next((case[k] for k in _QUESTION_KEYS if case.get(k) is not None), None)
    expected = next((case[k] for k in _EXPECTED_KEYS if case.get(k) is not None), None)
    if question is None:
        raise ValueError(f"case #{index + 1} is missing a 'question' (or query)")
    if expected is None:
        raise ValueError(f"case #{index + 1} is missing an 'expected_answer'")
    cid = str(case.get("id") or f"case-{index + 1}")
    return cid, str(question), str(expected)


# --------------------------------------------------------------------------
# Capture
# --------------------------------------------------------------------------


def _capture_one(
    parsed: tuple[str, str, str],
    retrieve_fn: RetrieveFn,
    generate_fn: GenerateFn,
    k: int,
) -> dict:
    cid, question, expected = parsed
    retrieved_field: list = []
    try:
        items = list(retrieve_fn(question))[:k]  # top-k, exactly as retrieve_fn returned
        retrieved_field = _retrieved_field(_pairs(items, k))
        answer = str(generate_fn(question, items))  # hand the generator those same items
    except Exception as exc:  # noqa: BLE001 - one bad case must not kill the batch
        logger.warning("capture failed for %s: %s", cid, exc)
        answer = f"{CAPTURE_ERROR_PREFIX} {type(exc).__name__}: {exc}"
    return {
        "id": cid,
        "question": question,
        "expected_answer": expected,
        "retrieved_chunks": retrieved_field,
        "generated_answer": answer,
    }


def capture_records(
    test_cases: TestCases,
    retrieve_fn: RetrieveFn,
    generate_fn: GenerateFn,
    k: int = 5,
    max_workers: int = 4,
) -> list[dict]:
    """Drive retrieve_fn + generate_fn over the cases into raw trace dicts.

    Raw dicts (with `retrieved_chunks` as {text, score}) are JSON-serializable
    and feed straight into `run_trace_dicts` / `ragdx eval`. Cases are validated
    up front (a malformed case raises); per-case retrieve/generate failures are
    captured, not raised. Runs with bounded concurrency and preserves order.
    """
    parsed = [_parse_case(i, c) for i, c in enumerate(_load_cases(test_cases))]
    if not parsed:
        return []

    records: list[dict | None] = [None] * len(parsed)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_to_index = {
            pool.submit(_capture_one, p, retrieve_fn, generate_fn, k): i
            for i, p in enumerate(parsed)
        }
        for future in as_completed(future_to_index):
            records[future_to_index[future]] = future.result()
    return [r for r in records if r is not None]


def capture_traces(
    test_cases: TestCases,
    retrieve_fn: RetrieveFn,
    generate_fn: GenerateFn,
    k: int = 5,
    max_workers: int = 4,
) -> list[Trace]:
    """Capture traces from your RAG system, ready for the diagnosis pipeline.

    Returns `Trace` objects (chunk text only — `Trace`'s shape). To keep
    retrieval scores for the report, use `capture_records` (raw dicts) with
    `run_trace_dicts`, or just call `capture_and_diagnose`.
    """
    records = capture_records(
        test_cases, retrieve_fn, generate_fn, k, max_workers=max_workers
    )
    return [Trace.from_raw(r) for r in records]


def capture_and_diagnose(
    test_cases: TestCases,
    retrieve_fn: RetrieveFn,
    generate_fn: GenerateFn,
    k: int = 5,
    max_workers: int = 4,
):
    """End-to-end: capture traces from your RAG system, then diagnose them.

    Returns the same `list[Result]` the rest of ragdx uses (scores preserved).
    """
    records = capture_records(
        test_cases, retrieve_fn, generate_fn, k, max_workers=max_workers
    )
    return run_trace_dicts(records)
