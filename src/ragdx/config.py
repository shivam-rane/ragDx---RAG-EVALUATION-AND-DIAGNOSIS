"""Runtime configuration, read from environment variables.

Kept dependency-free (no pydantic-settings) so the config layer is trivial to
read and override. A `.env` file, if present, is loaded best-effort.

Primary variables are ``RAGDX_*``; the conventional ``OPENAI_*`` variables are
accepted as a fallback so existing OpenAI setups work unchanged.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

# No silent provider default: leaving base_url empty makes a misconfiguration
# fail loudly at call time (see ragdx.llm) instead of quietly hitting OpenAI.
DEFAULT_BASE_URL = ""
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_API_STYLE = "openai"


def find_dotenv(start: str | os.PathLike[str] | None = None) -> Path | None:
    """Return the nearest ``.env``, searching the cwd and every parent up to the
    filesystem root. ``None`` if no ``.env`` exists anywhere on that path.
    """
    directory = Path(start).resolve() if start is not None else Path.cwd().resolve()
    for d in (directory, *directory.parents):
        candidate = d / ".env"
        if candidate.is_file():
            return candidate
    return None


def _load_dotenv(path: str | os.PathLike[str] | None = None) -> None:
    """Minimal .env loader: KEY=VALUE lines, ignores comments/blanks.

    With no explicit path, walks UP from the current working directory to the
    nearest ``.env`` so launch location no longer matters. Uses setdefault, so a
    variable already set in the environment is never overridden.
    """
    p = Path(path) if path is not None else find_dotenv()
    if p is None or not p.is_file():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


@dataclass(frozen=True)
class Settings:
    """Everything ragdx needs to talk to a chat endpoint.

    ``api_style`` selects the wire protocol (currently only ``"openai"``), so
    new providers can be added without touching callers.
    """

    base_url: str = DEFAULT_BASE_URL
    api_key: str = ""
    model: str = DEFAULT_MODEL
    api_style: str = DEFAULT_API_STYLE

    @classmethod
    def from_env(cls, load_dotenv: bool = True) -> "Settings":
        if load_dotenv:
            _load_dotenv()
        return cls(
            base_url=os.environ.get("RAGDX_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or DEFAULT_BASE_URL,  # "" when unconfigured -> fails loudly at call time
            api_key=os.environ.get("RAGDX_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or "",
            model=os.environ.get("RAGDX_MODEL") or DEFAULT_MODEL,
            api_style=os.environ.get("RAGDX_API_STYLE") or DEFAULT_API_STYLE,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings, loaded from the environment once."""
    return Settings.from_env()
