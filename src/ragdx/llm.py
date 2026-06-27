"""Provider-agnostic chat client.

`chat()` sends a single user prompt to whatever OpenAI-compatible endpoint the
`Settings` point at (OpenAI, Groq, Together, vLLM, Ollama, ...). `extract_json()`
pulls a JSON object out of a model's reply, tolerating code fences and preamble.

The `openai` package is imported lazily, so `extract_json` (and importing this
module from the diagnosis engine) never requires it to be installed.
"""

from __future__ import annotations

import json
import time
from functools import lru_cache
from typing import Optional

from ragdx.config import Settings, get_settings

# Up to (1 + _MAX_RETRIES) attempts on transient errors, with exponential backoff.
_MAX_RETRIES = 2
_BASE_DELAY = 0.5
_MAX_TOKENS = 1024

# temperature=0 (greedy) plus a fixed seed make repeated judge calls on the same
# trace as reproducible as the endpoint allows, so two diagnosis runs over the
# same questions don't drift on sampling noise.
_SEED = 0


class LLMError(RuntimeError):
    """A readable failure (auth, connection, or misconfiguration) from `chat`."""


def chat(
    prompt: str,
    settings: Optional[Settings] = None,
    max_tokens: Optional[int] = None,
) -> str:
    """Send `prompt` as a single user turn and return the model's text reply.

    `settings` defaults to the process-wide settings loaded from the
    environment. `max_tokens` overrides the default output budget for this call
    only (callers that emit large structured output — e.g. test-set generation —
    need more room than the judge's single verdict); leave it None for the
    default. Raises `LLMError` with actionable guidance on failure.
    """
    settings = settings or get_settings()
    if not settings.base_url:
        raise LLMError(
            "No LLM endpoint is configured: RAGDX_BASE_URL is unset and no .env "
            "was found (searched the current directory and every parent up to the "
            "filesystem root). Set RAGDX_BASE_URL — see .env.example — or run from a "
            "directory under your project's .env."
        )
    if settings.api_style == "openai":
        return _chat_openai(prompt, settings, max_tokens)
    raise LLMError(
        f"Unsupported RAGDX_API_STYLE={settings.api_style!r}. "
        "Supported styles: 'openai'."
    )


@lru_cache(maxsize=8)
def _openai_client(base_url: str, api_key: str):
    """Cache one OpenAI client per (base_url, api_key) — cheaper under concurrency."""
    if not base_url:
        # Without an explicit base_url the OpenAI SDK silently targets
        # api.openai.com; refuse instead of calling the wrong provider.
        raise LLMError(
            "No LLM endpoint configured (RAGDX_BASE_URL is empty). "
            "Set RAGDX_BASE_URL — see .env.example."
        )
    from openai import OpenAI

    return OpenAI(base_url=base_url, api_key=api_key or "sk-none")


def _chat_openai(
    prompt: str, settings: Settings, max_tokens: Optional[int] = None
) -> str:
    import openai

    client = _openai_client(settings.base_url, settings.api_key)
    transient = (
        openai.APIConnectionError,  # includes APITimeoutError
        openai.RateLimitError,
        openai.InternalServerError,
    )

    last_exc: Optional[Exception] = None
    for attempt in range(_MAX_RETRIES + 1):
        try:
            resp = client.chat.completions.create(
                model=settings.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens or _MAX_TOKENS,
                temperature=0,
                seed=_SEED,
            )
            return resp.choices[0].message.content or ""
        except transient as exc:
            last_exc = exc
            if attempt < _MAX_RETRIES:
                time.sleep(_BASE_DELAY * (2**attempt))
                continue
            raise LLMError(_connection_help(settings, exc)) from exc
        except (openai.AuthenticationError, openai.PermissionDeniedError) as exc:
            raise LLMError(_auth_help(settings, exc)) from exc
        except openai.NotFoundError as exc:
            raise LLMError(_model_help(settings, exc)) from exc
        except openai.APIStatusError as exc:
            raise LLMError(_request_help(settings, exc)) from exc

    # Unreachable, but keeps type-checkers and intent clear.
    raise LLMError(_connection_help(settings, last_exc))


def _config_block(settings: Settings) -> str:
    key_state = "<set>" if settings.api_key else "<empty>"
    return (
        f"  RAGDX_BASE_URL = {settings.base_url}\n"
        f"  RAGDX_API_KEY  = {key_state}\n"
        f"  RAGDX_MODEL    = {settings.model}\n"
        "Check these environment variables (see .env.example)."
    )


def _auth_help(settings: Settings, exc: Exception) -> str:
    return (
        "Authentication failed talking to the LLM endpoint "
        f"({exc.__class__.__name__}). Your API key was rejected.\n"
        f"{_config_block(settings)}"
    )


def _connection_help(settings: Settings, exc: Optional[Exception]) -> str:
    detail = f" ({exc.__class__.__name__})" if exc is not None else ""
    return (
        f"Could not reach the LLM endpoint{detail} after retries.\n"
        f"{_config_block(settings)}"
    )


def _model_help(settings: Settings, exc: Exception) -> str:
    return (
        f"Model {settings.model!r} was not found at the endpoint "
        f"({exc.__class__.__name__}).\n"
        f"{_config_block(settings)}"
    )


def _request_help(settings: Settings, exc: Exception) -> str:
    status = getattr(exc, "status_code", "?")
    return (
        f"The LLM endpoint rejected the request (HTTP {status}, "
        f"{exc.__class__.__name__}).\n"
        f"{_config_block(settings)}"
    )


def extract_json(raw: str) -> dict:
    """Extract a JSON object from a model reply.

    Strips ``` / ```json fences, then parses the substring spanning the first
    ``{`` to the last ``}``. Robust to leading/trailing prose. Raises
    ``ValueError("no JSON object in model response")`` when none is found.
    """
    text = (raw or "").strip()

    # Strip a surrounding code fence (```json ... ``` or ``` ... ```).
    if text.startswith("```"):
        text = text[3:]
        if text[:4].lower() == "json":
            text = text[4:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("no JSON object in model response")

    try:
        obj = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError("no JSON object in model response") from exc

    if not isinstance(obj, dict):
        raise ValueError("no JSON object in model response")
    return obj
