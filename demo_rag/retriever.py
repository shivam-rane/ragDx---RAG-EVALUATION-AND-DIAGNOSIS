"""TF-IDF retrieval over the demo corpus (self-contained, uses scikit-learn)."""

from __future__ import annotations

import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# A paragraph longer than this is split further so one giant chunk can't dominate
# the TF-IDF space (and so retrieved chunks stay readable in the diagnosis).
_CHUNK_MAX_CHARS = 700


def chunk_text(text: str, max_chars: int = _CHUNK_MAX_CHARS) -> list[str]:
    """Split raw document text into retrievable chunks.

    Paragraphs (blocks separated by blank lines) are the natural unit. A long
    paragraph is split further on sentence boundaries so no chunk dwarfs the
    others. Returns non-empty, stripped chunks.
    """
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    for para in paragraphs:
        if len(para) <= max_chars:
            chunks.append(para)
            continue
        buf = ""
        for sentence in re.split(r"(?<=[.!?])\s+", para):
            if buf and len(buf) + 1 + len(sentence) > max_chars:
                chunks.append(buf.strip())
                buf = sentence
            else:
                buf = f"{buf} {sentence}".strip() if buf else sentence
        if buf.strip():
            chunks.append(buf.strip())
    return chunks


class TfidfRetriever:
    def __init__(self, docs: list[str]) -> None:
        self.docs = list(docs)
        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._matrix = self._vectorizer.fit_transform(self.docs)

    def retrieve(self, question: str, k: int = 4) -> list[dict]:
        """Return the top-k documents as [{text, score}] by cosine similarity."""
        query_vec = self._vectorizer.transform([question])
        sims = cosine_similarity(query_vec, self._matrix)[0]
        ranked = sorted(range(len(self.docs)), key=lambda i: sims[i], reverse=True)[:k]
        return [{"text": self.docs[i], "score": round(float(sims[i]), 4)} for i in ranked]
