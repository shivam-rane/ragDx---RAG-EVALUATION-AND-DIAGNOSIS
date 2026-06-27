"""Detecting abstentions — answers that decline to answer ("I don't know").

A single source of truth for the abstention markers, shared by the diagnosis
engine (``judge``) and the offline benchmark scorer, so the two never drift.
"""

from __future__ import annotations

# Markers of a non-answer. Matched as substrings against a normalized
# (lower-cased, underscores -> spaces) string, so they catch both free-text
# refusals ("I don't know") and label tokens ("no_answer", "idk").
ABSTAIN_TOKENS: tuple[str, ...] = (
    "abstain",
    "refus",
    "unanswerable",
    "i don't know",
    "no answer",
    "idk",
)


# Typographic apostrophe/quote variants models emit; folded to a plain ASCII "'"
# so a token like "i don't know" matches "I don't know." regardless of quote style.
_APOSTROPHES = "’‘ʼ′"


def is_abstention(text: str) -> bool:
    """True if ``text`` reads as a non-answer (declines to answer)."""
    normalized = (text or "").strip().lower().replace("_", " ")
    for ch in _APOSTROPHES:
        normalized = normalized.replace(ch, "'")
    return any(token in normalized for token in ABSTAIN_TOKENS)
