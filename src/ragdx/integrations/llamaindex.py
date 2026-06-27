"""LlamaIndex adapter: turn a query engine (or retriever) into capture functions.

    from ragdx.integrations.llamaindex import from_llamaindex
    from ragdx.capture import capture_and_diagnose

    retrieve_fn, generate_fn = from_llamaindex(query_engine)
    results = capture_and_diagnose(cases, retrieve_fn, generate_fn, k=5)

ragdx pulls text (and score) from the retrieved nodes and runs the query engine
for the answer. It never touches your index or model directly.
"""

from __future__ import annotations

from typing import Callable


def _require_llamaindex() -> None:
    try:
        import llama_index  # noqa: F401
    except ImportError:
        try:
            import llama_index.core  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "from_llamaindex() requires LlamaIndex. Install it with: "
                "pip install llama-index"
            ) from exc


def _to_text(out: object) -> str:
    if isinstance(out, str):
        return out
    response = getattr(out, "response", None)  # LlamaIndex Response.response
    if isinstance(response, str):
        return response
    return str(out)


def from_llamaindex(query_engine_or_retriever) -> tuple[Callable, Callable]:
    """Return (retrieve_fn, generate_fn) compatible with `capture_traces`.

    Pass a query engine (has ``.retrieve`` and ``.query``) to capture both the
    retrieved nodes and a generated answer. A bare retriever (``.retrieve`` only)
    works for retrieval but cannot generate — pair it with your own generate_fn.
    """
    _require_llamaindex()
    obj = query_engine_or_retriever

    def retrieve_fn(question: str):
        if hasattr(obj, "retrieve"):
            return obj.retrieve(question)  # list[NodeWithScore] (.score, .node.text)
        raise TypeError("object must have .retrieve() to capture retrieved chunks")

    def generate_fn(question: str, chunks: list) -> str:
        if hasattr(obj, "query"):
            return _to_text(obj.query(question))
        raise TypeError(
            "object must have .query() to generate answers; pass a query engine, "
            "not a bare retriever"
        )

    return retrieve_fn, generate_fn
