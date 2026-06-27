"""Adapter so ragdx can diagnose the running demo_rag service.

This exposes the (retrieve_fn, generate_fn) pair ragdx's capture layer expects,
backed by demo_rag's HTTP /ask endpoint. It imports nothing from ragdx — it just
matches the callable shapes ragdx consumes.

Usage (two terminals):
    uvicorn demo_rag.app:app --port 8100
    ragdx run --cases data/cases_template.json --module demo_rag.ragdx_client:make_pipeline

Point at a different host/port with the DEMO_RAG_URL env var.
"""

from __future__ import annotations

import json
import os
import urllib.request

DEMO_RAG_URL = os.environ.get("DEMO_RAG_URL", "http://127.0.0.1:8100").rstrip("/")


def _ask(question: str) -> dict:
    request = urllib.request.Request(
        f"{DEMO_RAG_URL}/ask",
        data=json.dumps({"question": question}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        return json.loads(response.read().decode("utf-8"))


def make_pipeline():
    """Return (retrieve_fn, generate_fn). One /ask call yields both chunks and the
    answer, so retrieve_fn caches the response and generate_fn reads from it."""
    cache: dict[str, dict] = {}

    def retrieve(question: str) -> list[dict]:
        cache[question] = _ask(question)  # {"chunks": [...], "answer": "..."}
        return cache[question]["chunks"]

    def generate(question: str, chunks) -> str:
        return cache.get(question, {}).get("answer", "")

    return retrieve, generate
