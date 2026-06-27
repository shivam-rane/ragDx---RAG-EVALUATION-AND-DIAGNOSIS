"""HTTP adapter: point ragdx at a RAG service exposed over HTTP.

    from ragdx.integrations.http import from_http_endpoint
    from ragdx.capture import capture_and_diagnose

    retrieve_fn, generate_fn = from_http_endpoint("http://host:8100/ask")
    results = capture_and_diagnose(cases, retrieve_fn, generate_fn)

ragdx POSTs {"question": ...} to the URL once per case and reads the response via
a field mapping (defaults {chunks, text, score, answer}). One call returns both
the retrieved chunks and the answer; retrieve caches the response and generate
reads the cached answer. It owns nothing — it only calls the endpoint.
"""

from __future__ import annotations

import json
import urllib.request
from typing import Callable, Optional

DEFAULT_MAPPING = {"chunks": "chunks", "text": "text", "score": "score", "answer": "answer"}


def _map_chunks(data: dict, mapping: dict) -> list[dict]:
    """Pull the chunk list from a response into [{text, score?}] using the mapping."""
    out: list[dict] = []
    for item in data.get(mapping["chunks"]) or []:
        if isinstance(item, dict):
            text = item.get(mapping["text"])
            chunk = {"text": str(text if text is not None else item)}
            score = item.get(mapping["score"])
            if isinstance(score, (int, float)) and not isinstance(score, bool):
                chunk["score"] = float(score)
            out.append(chunk)
        else:
            out.append({"text": str(item)})
    return out


def _map_answer(data: dict, mapping: dict) -> str:
    answer = data.get(mapping["answer"])
    return str(answer) if answer is not None else ""


def from_http_endpoint(
    url: str, field_mapping: Optional[dict] = None, *, timeout: float = 90.0
) -> tuple[Callable, Callable]:
    """Return (retrieve_fn, generate_fn) that call the RAG endpoint at `url`."""
    mapping = {**DEFAULT_MAPPING, **(field_mapping or {})}
    cache: dict[str, dict] = {}

    def _ask(question: str) -> dict:
        request = urllib.request.Request(
            url,
            data=json.dumps({"question": question}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def retrieve(question: str) -> list[dict]:
        data = _ask(question)
        cache[question] = data
        return _map_chunks(data, mapping)

    def generate(question: str, chunks) -> str:
        data = cache.get(question) or _ask(question)
        return _map_answer(data, mapping)

    return retrieve, generate
