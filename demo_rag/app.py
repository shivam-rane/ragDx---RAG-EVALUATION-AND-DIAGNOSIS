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

import json
import os
import sys
import tempfile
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
# Startup corpus restore. demo_rag's corpus is in-memory, so a restart would
# normally drop everything that was /ingest-ed and revert to the built-in DOCS.
# To survive restarts, on boot we look for a corpus backup (a /corpus snapshot,
# shaped {"documents": [...]}). If it's present AND valid we start from it;
# otherwise we fall back to the built-in corpus. This is safe by construction:
# any missing file, unreadable file, bad JSON, wrong shape, or empty result
# yields the default corpus rather than an error.
#
# The backup path defaults to ``demo_rag_corpus_backup.json`` at the repo root
# (the parent of this package) and can be overridden with DEMO_RAG_CORPUS_BACKUP.
# --------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _backup_path() -> Path:
    """Resolve the corpus-backup file (env override, else repo-root default)."""
    override = os.environ.get("DEMO_RAG_CORPUS_BACKUP")
    return Path(override) if override else _REPO_ROOT / "demo_rag_corpus_backup.json"


def _read_corpus_backup(path: Path) -> list[str] | None:
    """Return validated documents from a corpus backup, or None to use defaults.

    Returns None (never raises) for every failure mode: the file is absent or
    unreadable, the JSON is malformed, the shape isn't {"documents": [str, ...]},
    or the result is empty after dropping non-string / blank entries.
    """
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("documents"), list):
        return None
    cleaned = [s.strip() for s in data["documents"] if isinstance(s, str) and s.strip()]
    return cleaned or None


def _initial_corpus() -> tuple[list[str], TfidfRetriever]:
    """Build the starting corpus: the backup if usable, else the built-in DOCS."""
    backup = _read_corpus_backup(_backup_path())
    if backup is not None:
        try:
            retriever = TfidfRetriever(backup)
        except Exception as exc:  # noqa: BLE001 - any index-build failure -> defaults
            print(
                f"demo_rag: corpus backup present but unusable ({exc}); "
                "starting from the built-in corpus.",
                file=sys.stderr,
            )
        else:
            print(
                f"demo_rag: restored {len(backup)} chunks from {_backup_path()}.",
                file=sys.stderr,
            )
            return backup, retriever
    docs = list(DOCS)
    return docs, TfidfRetriever(docs)


def _save_corpus_backup(docs: list[str]) -> None:
    """Persist the corpus to the backup file with an atomic write.

    Pairs with _read_corpus_backup: every successful /ingest writes the new
    corpus here so it is restored on the next boot. The write is atomic — we
    write a temp file in the same directory, fsync it, then os.replace() it over
    the target, so a crash mid-write can never leave a half-written (corrupt)
    backup; the old backup stays intact until the new one is complete.

    Best-effort: any failure is logged and swallowed so a save problem (e.g. a
    read-only disk) never breaks the /ingest response.
    """
    path = _backup_path()
    tmp: str | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"documents": docs}, ensure_ascii=False)
        fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".corpus_backup_", suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)  # atomic on the same filesystem
        tmp = None  # consumed by replace; nothing to clean up
    except Exception as exc:  # noqa: BLE001 - persistence is best-effort
        print(f"demo_rag: failed to save corpus backup ({exc}); continuing.", file=sys.stderr)
    finally:
        if tmp is not None and os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


# --------------------------------------------------------------------------
# Mutable corpus state. The corpus starts from _initial_corpus() (restored
# backup or built-in DOCS) and is replaced (or extended) by /ingest. A lock
# guards the swap because FastAPI runs sync endpoints in a threadpool, so
# /ask and /ingest can overlap.
# --------------------------------------------------------------------------
_lock = threading.Lock()
_docs, _retriever = _initial_corpus()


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
    # Persist the new corpus (outside the lock — disk I/O shouldn't block /ask)
    # so it survives a restart. Best-effort: a save failure never fails /ingest.
    _save_corpus_backup(docs)
    return {"status": "ok", "mode": mode, "chunks_ingested": len(new_chunks), "documents": total}


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    with _lock:
        retriever = _retriever
    chunks = retriever.retrieve(req.question, k=TOP_K)
    answer = _generate(req.question, chunks)
    return {"chunks": chunks, "answer": answer}
