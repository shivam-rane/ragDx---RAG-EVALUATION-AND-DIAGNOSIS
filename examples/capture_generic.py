"""Diagnose your OWN RAG system, end to end.

ragdx calls YOUR two functions — it never owns your vector DB, embeddings, or
model. Below: a real (keyword) retriever over a few docs + a real generator that
calls the configured model. Some questions the docs CAN answer, one they cannot
(it should surface as retrieval_miss).

Run:  python examples/capture_generic.py   (needs a configured .env — see .env.example)
"""

from ragdx.capture import capture_and_diagnose
from ragdx.llm import chat
from ragdx.pipeline import summarize
from ragdx.report import print_report

DOCS = [
    "The office is open Monday to Friday, 9am to 6pm.",
    "Full-time employees receive 20 paid vacation days per year.",
    "Employees may work remotely up to 3 days per week.",
    "The company matches 401(k) contributions up to 4% of salary.",
]


def retrieve(question):  # real keyword retriever -> ranked [{text, score}]
    q = set(question.lower().replace("?", "").split())
    scored = [{"text": d, "score": len(q & set(d.lower().split())) / len(q)} for d in DOCS]
    return sorted(scored, key=lambda c: -c["score"])


def generate(question, chunks):  # real generator: calls the configured model
    context = "\n".join(f"- {c['text']}" for c in chunks)
    return chat(
        "Answer using ONLY the context. If it is not there, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )


cases = [
    {"question": "How many vacation days do full-time employees get?", "expected_answer": "20 days per year."},
    {"question": "How much does the company match on 401(k)?", "expected_answer": "Up to 4% of salary."},
    {"question": "What is the CEO's annual salary?", "expected_answer": "Not in the handbook."},  # unanswerable -> retrieval_miss
]

results = capture_and_diagnose(cases, retrieve, generate, k=2)
print_report(results, summarize(results))
