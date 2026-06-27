"""Data models for ragdx.

The contracts that flow through the tool:

    Trace  ──▶ judge.diagnose ──▶ Judgment  ──▶ verdict.compute_verdict ──▶ Verdict
                                                                            │
                                                          Result(trace, judgment, verdict)
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field

# Sentinel placed in a trace's generated_answer when capture (retrieve/generate)
# failed — e.g. the RAG endpoint returned 5xx or timed out. It is not a real RAG
# output, so the diagnosis pipeline routes such traces to Verdict.ERROR rather
# than judging a non-answer (which would falsely read as retrieval_miss).
CAPTURE_ERROR_PREFIX = "[ragdx capture error]"


class Trace(BaseModel):
    """One RAG interaction to diagnose, in the diagnosis-core vocabulary.

    `chunks` are the chunks the pipeline retrieved and fed to the generator;
    `generated_answer` is what it produced; `expected_answer` is the reference.
    """

    id: str = ""
    question: str
    expected_answer: str
    chunks: list[str] = Field(default_factory=list)
    generated_answer: str

    @classmethod
    def from_raw(cls, raw: dict) -> "Trace":
        """Build a Trace from a loosely-structured dict, accepting common aliases.

        Aliases include query->question, contexts->chunks, response->
        generated_answer (full list in ``_TRACE_ALIASES``). Chunks may be
        strings or dicts (``text``/``content``/``page_content``...). Raises
        ``ValueError`` if a required field (question, expected_answer,
        generated_answer) is absent.
        """

        def pick(field: str, required: bool):
            for key in _TRACE_ALIASES[field]:
                value = raw.get(key)
                if value is not None:
                    return value
            if required:
                raise ValueError(
                    f"Trace.from_raw: missing required field {field!r} "
                    f"(looked for any of {_TRACE_ALIASES[field]})"
                )
            return None

        return cls(
            id=str(pick("id", required=False) or ""),
            question=str(pick("question", required=True)),
            expected_answer=str(pick("expected_answer", required=True)),
            chunks=_normalize_chunks(pick("chunks", required=False) or []),
            generated_answer=str(pick("generated_answer", required=True)),
        )


class Judgment(BaseModel):
    """The model's structured assessment of a single Trace.

    All four boolean signals are required: a malformed judge response should
    fail loudly rather than be silently mislabeled. The chunk pointers and the
    free-text fields are optional.
    """

    reachable: bool  # is the EXPECTED answer's key fact present in some chunk?
    reachable_chunk: int | None = None  # 1-based best supporting chunk, or null
    faithful: bool  # is the GENERATED answer grounded in the chunks?
    faithful_chunk: int | None = None  # 1-based chunk it is grounded in, or null
    correct: bool  # does the generated answer match the expected in substance?
    complete: bool  # does it cover EVERY part the question asks?
    missing: str = ""  # short phrase of what's wrong/missing, or ""
    rationale: str = ""  # 1-2 sentences citing chunk numbers


class Verdict(str, Enum):
    """The single localized diagnosis for a Trace (see verdict.compute_verdict)."""

    RETRIEVAL_MISS = "retrieval_miss"  # needed info in no chunk
    GENERATION_FAILURE = "generation_failure"  # answer not grounded in chunks
    RETRIEVAL_NOISE = "retrieval_noise"  # info present, answer wrong (distracted)
    INCOMPLETE = "incomplete"  # correct but only partial
    HEALTHY = "healthy"  # reachable, faithful, correct, complete
    ERROR = "error"  # diagnosis could not be produced (e.g. LLM/parse failure)


class RetrievedChunk(BaseModel):
    """A knowledge-base chunk returned by the retriever, with its score."""

    text: str
    score: float  # cosine similarity to the query
    index: int = -1  # 0-based position in the knowledge base


class Result(BaseModel):
    """The full outcome for one Trace: the model's Judgment and the Verdict.

    `retrieved` carries scored chunks when they are available (the live path);
    for pre-existing traces it stays empty and the report falls back to the
    trace's plain chunk texts.
    """

    trace: Trace
    judgment: Judgment
    verdict: Verdict
    retrieved: list[RetrievedChunk] = Field(default_factory=list)


# Field aliases accepted by `Trace.from_raw`, in priority order.
_TRACE_ALIASES: dict[str, tuple[str, ...]] = {
    "id": ("id", "trace_id", "_id"),
    "question": ("question", "query", "q"),
    "expected_answer": (
        "expected_answer",
        "expected",
        "reference",
        "gold_answer",
        "gold",
        "ground_truth",
    ),
    "chunks": (
        "chunks",
        "contexts",
        "context",
        "retrieved",
        "retrieved_chunks",
        "documents",
        "docs",
    ),
    "generated_answer": (
        "generated_answer",
        "response",
        "answer",
        "output",
        "prediction",
        "completion",
    ),
}

# Keys checked, in order, when a chunk is given as a dict rather than a string.
_CHUNK_TEXT_KEYS = ("text", "content", "chunk", "page_content", "body")


def _normalize_chunks(value) -> list[str]:
    """Coerce a chunks value (string, or list of strings/dicts) to list[str]."""
    if isinstance(value, str):
        value = [value]
    chunks: list[str] = []
    for item in value:
        if isinstance(item, str):
            chunks.append(item)
        elif isinstance(item, dict):
            for key in _CHUNK_TEXT_KEYS:
                text = item.get(key)
                if isinstance(text, str):
                    chunks.append(text)
                    break
            else:
                chunks.append(str(item))
        else:
            chunks.append(str(item))
    return chunks


def _resolve_chunks_field(raw: dict):
    for key in _TRACE_ALIASES["chunks"]:
        value = raw.get(key)
        if value is not None:
            return value
    return None


def scored_chunks_from_raw(raw: dict) -> list[RetrievedChunk]:
    """Extract scored chunks from a raw trace, preserving cosine scores.

    Returns a `RetrievedChunk` per chunk **only when every chunk is a dict with
    a numeric score** (so chunk numbering stays aligned with the indices the
    judge sees and with ``judgment.reachable_chunk``). Otherwise returns ``[]``
    and the report falls back to the trace's plain chunk texts.
    """
    value = _resolve_chunks_field(raw)
    if not isinstance(value, list) or not value:
        return []

    out: list[RetrievedChunk] = []
    for i, item in enumerate(value):
        if not isinstance(item, dict):
            return []
        text = next(
            (item[k] for k in _CHUNK_TEXT_KEYS if isinstance(item.get(k), str)), None
        )
        score = item.get("score")
        if text is None or not isinstance(score, (int, float)) or isinstance(score, bool):
            return []
        out.append(RetrievedChunk(text=text, score=float(score), index=i))
    return out
