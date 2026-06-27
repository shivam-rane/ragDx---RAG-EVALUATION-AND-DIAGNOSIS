"""LangChain adapter: turn a retriever + chain/LLM into capture functions.

    from ragdx.integrations.langchain import from_langchain
    from ragdx.capture import capture_and_diagnose

    retrieve_fn, generate_fn = from_langchain(retriever, qa_chain)
    results = capture_and_diagnose(cases, retrieve_fn, generate_fn, k=5)

ragdx pulls `page_content` from the retrieved Documents and runs the chain for
the answer. It never touches your vector store or model directly.
"""

from __future__ import annotations

from typing import Callable


def _require_langchain() -> None:
    try:
        import langchain_core  # noqa: F401
    except ImportError:
        try:
            import langchain  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "from_langchain() requires LangChain. Install it with: "
                "pip install langchain langchain-core"
            ) from exc


def _to_text(out: object) -> str:
    """Coerce a chain/LLM return value into a plain answer string."""
    if isinstance(out, str):
        return out
    content = getattr(out, "content", None)  # AIMessage / ChatMessage
    if isinstance(content, str):
        return content
    if isinstance(out, dict):
        for key in ("result", "answer", "output_text", "output", "text"):
            value = out.get(key)
            if isinstance(value, str):
                return value
    return str(out)


def from_langchain(retriever, chain_or_llm) -> tuple[Callable, Callable]:
    """Return (retrieve_fn, generate_fn) compatible with `capture_traces`.

    `retriever` is any LangChain retriever (``.invoke`` / ``.get_relevant_documents``).
    `chain_or_llm` is anything with ``.invoke`` (an LCEL chain, RetrievalQA, or a
    chat model); ragdx tries common input shapes and extracts the answer text.
    """
    _require_langchain()

    def retrieve_fn(question: str):
        if hasattr(retriever, "invoke"):
            return retriever.invoke(question)
        if hasattr(retriever, "get_relevant_documents"):
            return retriever.get_relevant_documents(question)
        raise TypeError("retriever must have .invoke() or .get_relevant_documents()")

    def generate_fn(question: str, chunks: list) -> str:
        if not hasattr(chain_or_llm, "invoke"):
            raise TypeError("chain_or_llm must support .invoke()")
        from ragdx.capture import chunk_text

        context = "\n\n".join(chunk_text(c) for c in chunks)  # chunks are Documents
        last_exc: Exception | None = None
        for payload in (
            {"question": question, "context": context},
            {"query": question},
            {"input": question},
            question,
        ):
            try:
                return _to_text(chain_or_llm.invoke(payload))
            except Exception as exc:  # noqa: BLE001 - try the next call shape
                last_exc = exc
        raise TypeError(
            f"could not call chain_or_llm.invoke() with a known input shape: {last_exc}"
        )

    return retrieve_fn, generate_fn
