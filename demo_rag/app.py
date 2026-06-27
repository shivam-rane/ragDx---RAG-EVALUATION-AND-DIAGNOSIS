"""demo_rag — a standalone, universal RAG service (the system ragdx diagnoses).

POST /ask    {"question": "..."}      -> {"chunks": [{"text","score"}], "answer": "..."}
POST /ingest {"documents": "...text..."} -> ingest arbitrary docs (also file upload)
GET  /corpus                          -> {"documents": [...]} currently ingested
GET  /health                          -> service + model status

Run it on its own port:
    uvicorn demo_rag.app:app --port 8100

It ships with a small built-in HR corpus, but /ingest lets it absorb ANY
documents at runtime, so it can answer questions about whatever the user uploads.
It uses TF-IDF over the current corpus for retrieval and the configured
OpenAI-compatible model for the answer (same RAGDX_* / OPENAI_* env as ragdx, so
your existing .env just works). It imports nothing from ragdx.
"""

from __future__ import annotations

import os
import threading
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from demo_rag.corpus import DOCS
from demo_rag.retriever import TfidfRetriever, chunk_text

app = FastAPI(title="demo_rag", docs_url="/docs")

# Demo service: allow the ragdx web UI (served from another port) to POST /ingest
# straight from the browser. Wide-open CORS is fine for a local demo target.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

TOP_K = 4

# --------------------------------------------------------------------------
# Mutable corpus state. The corpus starts as the built-in DOCS and is replaced
# (or extended) by /ingest. A lock guards the swap because FastAPI runs sync
# endpoints in a threadpool, so /ask and /ingest can overlap.
# --------------------------------------------------------------------------
_lock = threading.Lock()
_docs: list[str] = list(DOCS)
_retriever = TfidfRetriever(_docs)


class AskRequest(BaseModel):
    question: str


# --------------------------------------------------------------------------
# Model config — read the same env vars ragdx uses (no ragdx import).
# --------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _load_dotenv() -> None:
    directory = Path.cwd().resolve()
    for d in (directory, *directory.parents):
        env = d / ".env"
        if env.is_file():
            for line in env.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, _, value = line.partition("=")
                    os.environ.setdefault(key.strip(), value.strip().strip("'\""))
            return


def _model_config() -> tuple[str, str, str]:
    _load_dotenv()
    base = os.environ.get("RAGDX_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or ""
    key = os.environ.get("RAGDX_API_KEY") or os.environ.get("OPENAI_API_KEY") or "sk-none"
    model = os.environ.get("RAGDX_MODEL") or os.environ.get("OPENAI_MODEL") or "gpt-4o-mini"
    return base, key, model


@lru_cache(maxsize=4)
def _client(base_url: str, api_key: str):
    from openai import OpenAI

    return OpenAI(base_url=base_url, api_key=api_key)


def _generate(question: str, chunks: list[dict]) -> str:
    base, key, model = _model_config()
    if not base:
        raise HTTPException(
            status_code=500,
            detail="No model endpoint configured. Set RAGDX_BASE_URL (see .env.example).",
        )
    context = "\n".join(f"- {c['text']}" for c in chunks)
    prompt = (
        "You are an HR assistant. Answer the question using ONLY the context below. "
        "If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )
    try:
        resp = _client(base, key).chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            seed=0,  # temperature 0 + fixed seed => reproducible answers across runs
            max_tokens=400,
        )
    except Exception as exc:  # noqa: BLE001 - surface model errors to the caller
        raise HTTPException(status_code=502, detail=f"Model call failed: {exc}") from exc
    return (resp.choices[0].message.content or "").strip()


# --------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------


@app.get("/health")
def health() -> dict:
    base, _, model = _model_config()
    with _lock:
        n_docs = len(_docs)
    return {
        "status": "ok",
        "documents": n_docs,
        "model": model,
        "endpoint_configured": bool(base),
    }


@app.get("/corpus")
def corpus() -> dict:
    """Expose the exact documents this service retrieves over, so a test-set
    generator can draft questions from the SAME corpus (not a mismatched one).

    Returns whatever is currently ingested — the built-in corpus until /ingest
    replaces it."""
    with _lock:
        return {"documents": list(_docs)}


@app.post("/ingest")
async def ingest(request: Request) -> dict:
    """Ingest arbitrary documents and rebuild the retrieval index over them.

    Accepts either a JSON body ``{"documents": "...", "mode": "replace"|"add"}``
    or a multipart upload (a ``file`` field, or a ``documents`` form field, with
    an optional ``mode`` field). ``mode=replace`` (default) swaps the corpus;
    ``mode=add`` appends to it. After this returns, /ask and /corpus reflect the
    new documents.
    """
    content_type = request.headers.get("content-type", "")
    mode = "replace"
    if "application/json" in content_type:
        try:
            body = await request.json()
        except Exception as exc:  # noqa: BLE001 - report a bad body plainly
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc
        if not isinstance(body, dict) or "documents" not in body:
            raise HTTPException(status_code=400, detail='JSON body must include "documents".')
        text = str(body.get("documents") or "")
        mode = str(body.get("mode") or "replace")
    elif "multipart/form-data" in content_type:
        form = await request.form()
        upload = form.get("file")
        if upload is not None and hasattr(upload, "read"):
            text = (await upload.read()).decode("utf-8", errors="replace")
        else:
            text = str(form.get("documents") or "")
        mode = str(form.get("mode") or "replace")
    else:
        raise HTTPException(
            status_code=415,
            detail='Send application/json {"documents": "..."} or multipart/form-data.',
        )

    new_chunks = chunk_text(text)
    if not new_chunks:
        raise HTTPException(status_code=400, detail="No usable document text to ingest.")
    if mode not in ("replace", "add"):
        raise HTTPException(status_code=400, detail="mode must be 'replace' or 'add'.")

    global _docs, _retriever
    with _lock:
        docs = (_docs + new_chunks) if mode == "add" else new_chunks
        retriever = TfidfRetriever(docs)  # build before swapping, so /ask never sees a half-state
        _docs, _retriever = docs, retriever
        total = len(_docs)
    return {"status": "ok", "mode": mode, "chunks_ingested": len(new_chunks), "documents": total}


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    with _lock:
        retriever = _retriever
    chunks = retriever.retrieve(req.question, k=TOP_K)
    answer = _generate(req.question, chunks)
    return {"chunks": chunks, "answer": answer}
