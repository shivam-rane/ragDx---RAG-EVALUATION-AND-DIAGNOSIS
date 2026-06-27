"""The diagnosis core: turn a Trace into a structured Judgment via one LLM call.

A single prompt asks the model for every signal at once (reachable, faithful,
correct, complete, ...). `verdict.compute_verdict` then localizes the failure
deterministically from that Judgment — no further model calls.
"""

from __future__ import annotations

from ragdx.abstention import is_abstention
from ragdx.llm import chat, extract_json
from ragdx.models import Judgment, Trace

# Placeholders ({question} etc.) are filled with str.replace, NOT str.format,
# so the literal JSON braces in the shape below stay untouched.
JUDGE_PROMPT = """You are diagnosing a single RAG (retrieval-augmented generation) answer.
Judge by MEANING, not wording: paraphrases, synonyms, and reordered facts all count as matching.

QUESTION:
{question}

EXPECTED ANSWER:
{expected_answer}

RETRIEVED CHUNKS:
{chunks}

GENERATED ANSWER:
{generated_answer}

Judge each field:
1. reachable: Do the retrieved chunks contain the information needed for the EXPECTED answer? If the chunks support the MAIN part of the expected answer, set reachable=true even if a minor part is missing. Only set it false if the key fact is in NO chunk.
2. reachable_chunk: The 1-based number of the chunk that best supports the expected answer, or null if none.
3. faithful: Is EVERY specific claim in the GENERATED answer SUPPORTED by the retrieved chunks? "Supported" means the claim is stated in, OR directly derivable from, at least one chunk using ONLY the chunks themselves (no outside knowledge). Procedure: scan the generated answer one sentence at a time and check each specific fact it asserts — names, numbers, dates, quantities, entities, places, attributions, claims — against the chunks.
   COUNT AS SUPPORTED (do NOT flag): exact restatements, paraphrases, synonyms, summary-level generalizations, reordering, and details that follow unambiguously from what a chunk says (including combining two stated facts). Rewording the chunk in different words is not a hallucination, and a detail a careful reader could derive from the chunks alone is supported.
   FLAG AS UNFAITHFUL (set faithful=false): any NEW specific fact the chunks neither state nor make directly derivable — e.g. supplying a name, number, date, statistic, quotation, or source/attribution that adds information not present in the chunks. An added but uncontradicted specific is still a hallucination: "nothing contradicts it" is NOT enough — absence of support is itself unfaithfulness.
   A claim present in SOME chunk is supported even if that chunk is the wrong or irrelevant one for the question — drawing on a wrong-but-retrieved chunk is retrieval noise, judged later by 'correct', not a faithfulness problem. Set faithful=true only when every claim is supported; otherwise faithful=false.
4. faithful_chunk: The 1-based number of the chunk the generated answer is drawn from, or null if it is grounded in no chunk.
5. correct: Are the facts the generated answer DOES state accurate and consistent with the expected answer? Judge ONLY the accuracy of what is stated, not its coverage. A partial answer whose stated facts are right is still correct=true. Set correct=false only if the answer states something wrong or contradicts the expected answer — NOT merely for omitting parts (omissions are judged by 'complete').
6. complete: Does the generated answer cover EVERY part the question asks? Set complete=false if it answers only some of the parts, even when the parts it does answer are correct.
7. missing: A short phrase naming what is wrong or missing, or "" if nothing.
8. rationale: 1-2 sentences justifying the judgment, citing chunk numbers. If reachable=false, lead with the retrieval root cause — state that the information needed for the expected answer is absent from every retrieved chunk — before any comment on the generated answer, so the explanation matches the retrieval-miss stage.

Return ONLY a JSON object, no markdown fences, no preamble, with exactly this shape:
{
  "reachable": true,
  "reachable_chunk": 1,
  "faithful": true,
  "faithful_chunk": 1,
  "correct": true,
  "complete": true,
  "missing": "",
  "rationale": "..."
}
"""


def number_chunks(chunks: list[str]) -> str:
    """Render chunks as a numbered list the prompt and the model can cite."""
    if not chunks:
        return "(no chunks were retrieved)"
    return "\n\n".join(f"[{i}] {c}" for i, c in enumerate(chunks, start=1))


def build_prompt(trace: Trace) -> str:
    """Fill JUDGE_PROMPT for a single Trace."""
    return (
        JUDGE_PROMPT.replace("{question}", trace.question)
        .replace("{expected_answer}", trace.expected_answer)
        .replace("{chunks}", number_chunks(trace.chunks))
        .replace("{generated_answer}", trace.generated_answer)
    )


def apply_abstention_guard(
    judgment: Judgment, generated_answer: str, expected_answer: str
) -> Judgment:
    """Re-localize an abstention so a non-answer lands on the right verdict.

    An "I don't know" / "not in the documents" asserts no claims, so the judge
    often marks it *vacuously* faithful and correct ("every claim is supported"
    holds when there are no claims) — which would let a non-answer slip into
    ``retrieval_noise`` or ``healthy``. We override that deterministically:

    * Expected answer is ALSO an abstention — the question is unanswerable and
      the RAG rightly declined: ``healthy``. Declining an unanswerable question
      is correct behaviour, not a fault, so we pin the healthy signals.
    * Otherwise the RAG owed a real answer but declined. An abstention invents
      nothing, so it is NOT a ``generation_failure`` (which means contradicting
      or inventing facts). We leave faithful/correct true and set
      ``complete=false``, so ``compute_verdict`` localizes it to
      ``retrieval_miss`` when the evidence was absent (``reachable`` is checked
      first) and ``incomplete`` when it was present but unused. An abstention
      therefore never lands on ``generation_failure``.

    Mutates and returns ``judgment``.
    """
    if not is_abstention(generated_answer):
        return judgment
    if is_abstention(expected_answer):
        # Correct refusal of an unanswerable question -> healthy. The chunks do
        # support the (negative) expected answer, so reachable is true here.
        judgment.reachable = True
        judgment.faithful = True
        judgment.correct = True
        judgment.complete = True
        return judgment
    # Declined a question that had a real answer: route via retrieval_miss /
    # incomplete, never generation_failure. A non-answer cites no chunk.
    judgment.faithful = True
    judgment.correct = True
    judgment.complete = False
    judgment.faithful_chunk = None
    return judgment


def diagnose(trace: Trace) -> Judgment:
    """Number the chunks, fill the prompt, call the LLM, and parse a Judgment."""
    raw = chat(build_prompt(trace))
    data = extract_json(raw)
    judgment = Judgment.model_validate(data)
    return apply_abstention_guard(
        judgment, trace.generated_answer, trace.expected_answer
    )
