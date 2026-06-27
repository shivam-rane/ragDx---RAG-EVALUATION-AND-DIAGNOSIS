"""Tests for the TF-IDF retriever (local, no network)."""

from __future__ import annotations

from ragdx.retrieval import Retriever, split_chunks

KB = """The Eiffel Tower is in Paris, France.

The Great Barrier Reef is off the coast of Australia.

Mount Everest is the tallest mountain on Earth."""


def test_split_chunks_on_blank_lines():
    chunks = split_chunks(KB)
    assert len(chunks) == 3
    assert chunks[0].startswith("The Eiffel Tower")


def test_retrieve_ranks_relevant_chunk_first():
    r = Retriever(KB)
    top = r.retrieve("Where is the Eiffel Tower?", k=2)
    assert len(top) == 2
    assert "Eiffel Tower" in top[0].text
    # Scores are descending cosine similarities.
    assert top[0].score >= top[1].score
    assert top[0].index == 0


def test_retrieve_k_caps_at_chunk_count():
    r = Retriever(KB)
    assert len(r.retrieve("mountain", k=99)) == 3


def test_retrieve_empty_kb_returns_nothing():
    assert Retriever("").retrieve("anything", k=3) == []
