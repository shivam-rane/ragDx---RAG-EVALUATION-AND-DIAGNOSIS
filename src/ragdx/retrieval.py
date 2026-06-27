"""A light retriever over a knowledge base.

Default method is **TF-IDF** (scikit-learn) — pure-local, no model downloads.
An optional **embeddings** method is available behind a flag; it calls the
configured OpenAI-compatible embeddings endpoint, so it still needs no local
model weights but does require network + an embeddings-capable model.

    Retriever(kb)                          # TF-IDF (default)
    Retriever(kb, method="embeddings")     # remote embeddings via RAGDX_EMBED_MODEL

The knowledge base is a single string; chunks are split on blank lines.
"""

from __future__ import annotations

import os
import re

from ragdx.models import RetrievedChunk

DEFAULT_EMBED_MODEL = "text-embedding-3-small"


def split_chunks(kb: str) -> list[str]:
    """Split a knowledge-base string into chunks on blank lines."""
    parts = re.split(r"\n\s*\n", kb.strip())
    return [p.strip() for p in parts if p.strip()]


class Retriever:
    """Rank knowledge-base chunks against a query by cosine similarity.

    Parameters
    ----------
    kb:
        The knowledge base as one string; split into chunks on blank lines.
    method:
        ``"tfidf"`` (default, local, no downloads) or ``"embeddings"`` (remote,
        via the configured OpenAI-compatible endpoint).
    embed_model:
        Embeddings model name for ``method="embeddings"``. Defaults to
        ``RAGDX_EMBED_MODEL`` or ``text-embedding-3-small``.
    """

    def __init__(
        self, kb: str, method: str = "tfidf", embed_model: str | None = None
    ) -> None:
        self.chunks = split_chunks(kb)
        self.method = method

        if method == "tfidf":
            self._init_tfidf()
        elif method == "embeddings":
            self.embed_model = embed_model or os.environ.get(
                "RAGDX_EMBED_MODEL", DEFAULT_EMBED_MODEL
            )
            self._init_embeddings()
        else:
            raise ValueError(
                f"Unknown retrieval method {method!r}; use 'tfidf' or 'embeddings'."
            )

    # -- TF-IDF -----------------------------------------------------------

    def _init_tfidf(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vectorizer = TfidfVectorizer()
        self._matrix = (
            self._vectorizer.fit_transform(self.chunks) if self.chunks else None
        )

    def _tfidf_scores(self, query: str):
        from sklearn.metrics.pairwise import cosine_similarity

        query_vec = self._vectorizer.transform([query])
        return cosine_similarity(query_vec, self._matrix)[0]

    # -- Embeddings (optional) -------------------------------------------

    def _init_embeddings(self) -> None:
        self._matrix = self._embed(self.chunks) if self.chunks else None

    def _embed(self, texts: list[str]):
        import numpy as np

        from ragdx.config import get_settings
        from ragdx.llm import _openai_client

        settings = get_settings()
        client = _openai_client(settings.base_url, settings.api_key)
        resp = client.embeddings.create(model=self.embed_model, input=list(texts))
        vecs = np.array([d.embedding for d in resp.data], dtype=float)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0  # avoid divide-by-zero
        return vecs / norms  # L2-normalized, so dot product == cosine

    def _embedding_scores(self, query: str):
        query_vec = self._embed([query])[0]
        return self._matrix @ query_vec

    # -- Public API -------------------------------------------------------

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        """Return the top-`k` chunks for `query`, highest cosine score first."""
        if not self.chunks or k <= 0:
            return []

        if self.method == "tfidf":
            scores = self._tfidf_scores(query)
        else:
            scores = self._embedding_scores(query)

        # Indices of the top-k scores, sorted descending.
        ranked = sorted(range(len(self.chunks)), key=lambda i: scores[i], reverse=True)
        return [
            RetrievedChunk(text=self.chunks[i], score=float(scores[i]), index=i)
            for i in ranked[:k]
        ]
