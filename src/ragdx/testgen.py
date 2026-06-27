"""Auto-generate a {question, expected_answer} test set from documents.

An LLM reads the documents and writes questions a good RAG system should answer
from them (with tight expected answers), plus some DELIBERATELY UNANSWERABLE
questions — plausible queries the documents do NOT cover — to probe whether the
retriever surfaces nothing (which ragdx diagnoses as retrieval_miss).

This is a FAST DRAFT for human review: the ground truth is model-written, so the
answer key is only as good as the generating model. It produces a test set; it
runs and judges nothing.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional, Sequence, Union

from ragdx.config import Settings
from ragdx.llm import chat

Documents = Union[str, Path, Sequence[str]]

_MAX_DOC_CHARS = 12000
_DOC_SUFFIXES = (".txt", ".md", ".markdown", ".rst", ".text")

# The generator makes ONE LLM call, so a malformed-JSON reply has no batch to
# absorb it (unlike the judge, whose per-trace failures degrade to ERROR results
# in the pipeline). Free models often wrap JSON in markdown fences or commentary;
# _extract_cases tolerates that, and we retry the whole call this many times
# before surfacing the error (with the raw output) so a flaky reply still recovers.
_MAX_JSON_ATTEMPTS = 5

# The whole test set (n + n_unanswerable cases, each a question + grounded answer)
# is emitted in one reply, so it needs a far larger output budget than the judge's
# one-line verdict — too small and the JSON array is truncated mid-case before it
# closes. ~340 tokens/case headroom; passed to chat() as a per-call override.
_GEN_MAX_TOKENS = 4096

# Appended on the FINAL attempt only — a last, blunt push for bare JSON.
_STRICT_JSON_SUFFIX = (
    "\n\nCRITICAL: Respond with ONLY the raw JSON object specified above — no "
    "markdown code fences, no ```json, no preamble, no explanation, and no text "
    "before or after it. Your entire reply must be valid JSON and nothing else."
)

# Placeholders filled with str.replace (NOT format) so the literal JSON braces survive.
GENERATE_PROMPT = """You are building an evaluation test set for a retrieval-augmented (RAG) system.
Read the DOCUMENTS below and write realistic test questions of TWO kinds.

1. ANSWERABLE — {n} questions a good RAG system should answer USING ONLY these
   documents. For each, give a TIGHT, specific expected_answer, phrased the way the
   documents state it, with the answer DIRECTLY SUPPORTED by the documents. Set
   "answerable": true.

2. UNANSWERABLE — {n_unanswerable} questions that probe the retriever. FIRST identify
   subjects the documents do NOT discuss at all; each unanswerable question must be
   about such a subject. Its answer must NOT appear in ANY document and must NOT be
   inferable from them. Do NOT reuse a topic that any document covers — if a document
   mentions it (even briefly), it is ANSWERABLE and does not belong here. The question
   should still be a realistic thing a user might ask this system. Set expected_answer
   to "Not covered by the provided documents." and "answerable": false.

Make the questions varied and realistic, not trivial restatements of a sentence.

Return ONLY a JSON object — no markdown fences, no preamble — with exactly this shape:
{
  "cases": [
    {"question": "...", "expected_answer": "...", "answerable": true},
    {"question": "...", "expected_answer": "Not covered by the provided documents.", "answerable": false}
  ]
}

DOCUMENTS:
{documents}
"""


def _read_documents(documents: Documents) -> str:
    """Resolve a document source to one text blob.

    Accepts a list of strings/chunks, a path to a text/markdown file, a path to a
    directory of such files, or raw text.
    """
    if isinstance(documents, (list, tuple)):
        return "\n\n".join(str(d) for d in documents)

    candidate = Path(documents) if isinstance(documents, (str, Path)) else None
    try:
        is_path = candidate is not None and candidate.exists()
    except OSError:
        is_path = False

    if is_path:
        if candidate.is_dir():
            parts = [
                f.read_text(encoding="utf-8", errors="replace")
                for f in sorted(candidate.rglob("*"))
                if f.is_file() and f.suffix.lower() in _DOC_SUFFIXES
            ]
            return "\n\n".join(parts)
        return candidate.read_text(encoding="utf-8", errors="replace")

    return str(documents)  # raw text


def _strip_code_fences(text: str) -> str:
    """Return the inside of the first ```...``` fence, else the text unchanged.

    Models routinely wrap JSON in ```json ... ``` (often with prose around the
    fence). Pull the fenced content out; if there's a stray opening fence with no
    close, just drop the fence markers and keep the rest.
    """
    text = text.strip()
    match = re.search(r"```[a-zA-Z0-9_-]*\s*\n?(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return re.sub(r"```[a-zA-Z0-9_-]*", "", text).replace("```", "").strip()


# Keys (besides "cases") under which a model has been seen to nest the test set.
_ALT_CASE_KEYS = ("test_set", "testset", "tests", "questions", "items", "data", "results")


def _balanced_end(text: str, start: int) -> Optional[int]:
    """Index just past the JSON value opening at ``start``, or None if unbalanced.

    Walks forward tracking nesting depth and string/escape state so braces or
    brackets inside string literals don't fool the matcher.
    """
    opener = text[start]
    closer = {"{": "}", "[": "]"}[opener]
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return i + 1
    return None  # opener never closed


def _as_cases(value: object) -> Optional[tuple[int, list]]:
    """Coerce a parsed JSON value into a ``(priority, cases_list)`` pair, or None.

    Accepts whatever reasonable shape a model returns: a bare array of cases, the
    documented ``{"cases": [...]}``, an answerable/unanswerable split, a differently
    named key (see ``_ALT_CASE_KEYS``), or a dict with exactly one array value.
    Higher priority = a more confident match (used to pick among several blocks).
    """
    if isinstance(value, list):
        return (1, value)
    if not isinstance(value, dict):
        return None
    if isinstance(value.get("cases"), list):
        return (3, value["cases"])
    split: list = []
    for key in ("answerable", "unanswerable"):
        if isinstance(value.get(key), list):
            split.extend(value[key])
    if split:
        return (2, split)
    for key in _ALT_CASE_KEYS:
        if isinstance(value.get(key), list):
            return (2, value[key])
    lists = [v for v in value.values() if isinstance(v, list)]
    if len(lists) == 1:
        return (2, lists[0])
    return None


def _extract_cases(raw: str) -> list:
    """Pull the list of test cases out of a model reply, however it's wrapped.

    Strips markdown fences, then scans EVERY balanced JSON block in the reply
    (reasoning models often emit prose/thinking first and the JSON last) and
    returns the best-matching cases array — preferring a ``cases`` key, then later
    blocks. Raises ``ValueError`` (so the caller can retry / surface the raw
    output) if no JSON block yielding a cases array is found.
    """
    text = _strip_code_fences(raw or "")
    best: Optional[tuple[tuple[int, int], list]] = None
    i = 0
    while i < len(text):
        if text[i] in "{[":
            end = _balanced_end(text, i)
            if end is not None:
                try:
                    value = json.loads(text[i:end])
                except ValueError:
                    value = None
                if value is not None:
                    cand = _as_cases(value)
                    if cand is not None:
                        prio, cases = cand
                        n_dicts = sum(1 for c in cases if isinstance(c, dict))
                        score = (prio, n_dicts)
                        # >= so a later, equally-good block wins (JSON tends to come last).
                        if best is None or score >= best[0]:
                            best = (score, cases)
                i = end
                continue
        i += 1
    if best is not None:
        return best[1]
    # Nothing balanced parsed as a cases array — the reply may be a test set whose
    # JSON was truncated at the token limit (the wrapper array/object never closes).
    # Salvage the case objects that DID arrive intact rather than failing outright.
    salvaged = _salvage_truncated_cases(text)
    if salvaged:
        return salvaged
    raise ValueError("no JSON cases array found in model response")


def _salvage_truncated_cases(text: str) -> list:
    """Recover complete case objects from a reply whose JSON was cut off.

    Scans for every balanced ``{...}`` object (the unterminated wrapper and the
    final half-written case are simply skipped) and keeps those that look like a
    case — a dict with non-empty string ``question`` and ``expected_answer``.
    """
    out: list = []
    i = 0
    while i < len(text):
        if text[i] == "{":
            end = _balanced_end(text, i)
            if end is not None:
                try:
                    obj = json.loads(text[i:end])
                except ValueError:
                    obj = None
                if (
                    isinstance(obj, dict)
                    and isinstance(obj.get("question"), str)
                    and obj["question"].strip()
                    and isinstance(obj.get("expected_answer"), str)
                    and obj["expected_answer"].strip()
                ):
                    out.append(obj)
                    i = end
                    continue
        i += 1
    return out


def generate_test_set(
    documents: Documents,
    n: int = 10,
    n_unanswerable: int = 2,
    settings: Optional[Settings] = None,
) -> list[dict]:
    """Draft `[{question, expected_answer, answerable}]` from documents via the LLM.

    `n` grounded (answerable) pairs + `n_unanswerable` probe questions the documents
    do not cover. Raises ValueError if no document text is available or the model
    returns no usable cases; LLMError propagates from the model call.
    """
    text = _read_documents(documents).strip()
    if not text:
        raise ValueError("No document text provided.")
    if len(text) > _MAX_DOC_CHARS:
        text = text[:_MAX_DOC_CHARS]

    prompt = (
        GENERATE_PROMPT.replace("{n_unanswerable}", str(n_unanswerable))
        .replace("{n}", str(n))
        .replace("{documents}", text)
    )
    cases: Optional[list] = None
    last_exc: Optional[ValueError] = None
    last_raw: str = ""
    for attempt in range(_MAX_JSON_ATTEMPTS):
        # After the first try, hard-press the model for bare JSON (it ignored the
        # base instruction once already); the pressure escalates each retry.
        attempt_prompt = prompt if attempt == 0 else prompt + _STRICT_JSON_SUFFIX
        last_raw = chat(attempt_prompt, settings, max_tokens=_GEN_MAX_TOKENS)
        try:
            cases = _extract_cases(last_raw)
            break
        except ValueError as exc:  # no usable JSON in the reply — retry
            last_exc = exc
    if cases is None:
        preview = last_raw.strip() or "<empty response>"
        if len(preview) > 1500:
            preview = preview[:1500] + " …[truncated]"
        raise ValueError(
            f"Model returned no parseable JSON after {_MAX_JSON_ATTEMPTS} attempts "
            f"({last_exc}). Raw model output (last attempt):\n{preview}"
        )

    # Dedupe by question and cap to the requested counts. A looping model can echo
    # the same handful of questions many times (e.g. ~18 unique ballooned to 100+);
    # answerable and unanswerable are capped independently so the probe questions
    # are never crowded out by repeated answerable ones.
    out: list[dict] = []
    seen: set[str] = set()
    kept_answerable = 0
    kept_unanswerable = 0
    for case in cases:
        if not isinstance(case, dict):
            continue
        question = case.get("question")
        expected = case.get("expected_answer")
        if not isinstance(question, str) or not question.strip():
            continue
        if not isinstance(expected, str) or not expected.strip():
            continue
        key = question.strip().casefold()
        if key in seen:
            continue
        answerable = bool(case.get("answerable", True))
        if answerable:
            if kept_answerable >= n:
                continue
            kept_answerable += 1
        else:
            if kept_unanswerable >= n_unanswerable:
                continue
            kept_unanswerable += 1
        seen.add(key)
        item = {"question": question.strip(), "expected_answer": expected.strip()}
        if "answerable" in case:
            item["answerable"] = bool(case["answerable"])
        out.append(item)

    if not out:
        raise ValueError("Model returned no usable cases.")
    return out
