"""FastAPI adapter exposing the ragdx pipeline over HTTP for the /web frontend.

This is a thin transport layer — it adds NO diagnosis logic. /diagnose calls the
same `pipeline.run_trace_dicts` + `summarize` the CLI uses and returns exactly the
`report.to_json` payload, so the web app renders what the engine decided and
cannot re-judge.

Run:  uvicorn server:app --reload --port 8000   then open  http://localhost:8000/
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ragdx.capture import capture_and_diagnose
from ragdx.config import Settings
from ragdx.integrations.http import from_http_endpoint
from ragdx.llm import chat
from ragdx.pipeline import run_trace_dicts, summarize
from ragdx.report import to_json

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
SAMPLE = ROOT / "data" / "sample_traces.json"

app = FastAPI(title="ragdx", docs_url=None, redoc_url=None)


@app.get("/config")
def get_config() -> dict:
    s = Settings.from_env()
    return {
        "model": s.model,
        "base_url": s.base_url,
        "api_style": s.api_style,
        "api_key_set": bool(s.api_key),
    }


@app.post("/check")
def post_check() -> dict:
    s = Settings.from_env()
    try:
        reply = chat("Reply with exactly the word: ok", s)
        return {"ok": True, "message": f"OK — model replied {reply.strip()[:60]!r}"}
    except Exception as exc:  # noqa: BLE001 - report any failure verbatim
        return {"ok": False, "message": f"{type(exc).__name__}: {exc}"}


class DiagnoseRequest(BaseModel):
    traces: list[dict]


@app.post("/diagnose")
def post_diagnose(req: DiagnoseRequest) -> JSONResponse:
    if not req.traces:
        raise HTTPException(status_code=400, detail="No traces provided.")
    try:
        results = run_trace_dicts(req.traces)
    except ValueError as exc:  # missing required field in a trace
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    summary = summarize(results)
    # Return exactly the report payload — same bytes the CLI's --json writes.
    return JSONResponse(content=json.loads(to_json(results, summary)))


class FieldMapping(BaseModel):
    """Which keys in the endpoint's JSON response hold what (defaults shown)."""

    chunks: str = "chunks"  # response[chunks] -> list of chunks
    text: str = "text"  # chunk[text] -> chunk text
    score: str = "score"  # chunk[score] -> chunk score (optional)
    answer: str = "answer"  # response[answer] -> generated answer


class DiagnoseLiveRequest(BaseModel):
    endpoint_url: str
    test_cases: list[dict]
    field_mapping: FieldMapping = FieldMapping()


@app.post("/diagnose_live")
def post_diagnose_live(req: DiagnoseLiveRequest) -> JSONResponse:
    """Capture traces from a live RAG endpoint (server-side, no browser CORS),
    then run the SAME diagnosis pipeline as /diagnose."""
    if not req.test_cases:
        raise HTTPException(status_code=400, detail="No test cases provided.")
    if not req.endpoint_url.lower().startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="endpoint_url must be an http(s) URL.")

    retrieve_fn, generate_fn = from_http_endpoint(
        req.endpoint_url, req.field_mapping.model_dump()
    )
    try:
        results = capture_and_diagnose(req.test_cases, retrieve_fn, generate_fn)
    except ValueError as exc:  # malformed test case (missing question/expected)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    summary = summarize(results)
    return JSONResponse(content=json.loads(to_json(results, summary)))


class FetchCorpusRequest(BaseModel):
    endpoint_url: str


@app.post("/fetch_corpus")
def post_fetch_corpus(req: FetchCorpusRequest) -> dict:
    """Pull the corpus the target RAG retrieves over, so the test set is drafted
    from the SAME documents the endpoint uses (not a mismatched paste).

    Tries `<base>/corpus` then `<base>/documents` (base = the /ask URL minus its
    last path segment). The endpoint must expose one of these; otherwise the user
    pastes the documents manually.
    """
    if not req.endpoint_url.lower().startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="endpoint_url must be an http(s) URL.")
    base = req.endpoint_url.rstrip("/").rsplit("/", 1)[0]
    errors = []
    for path in ("/corpus", "/documents"):
        url = base + path
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                data = json.loads(response.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001 - try the next convention
            errors.append(f"{url}: {type(exc).__name__}")
            continue
        docs = data.get("documents") if isinstance(data, dict) else data
        if isinstance(docs, list):
            docs = "\n\n".join(str(d) for d in docs)
        if isinstance(docs, str) and docs.strip():
            return {"documents": docs, "source": url}
    raise HTTPException(
        status_code=404,
        detail="Could not fetch a corpus from the endpoint (tried /corpus, /documents). "
        "Paste the documents the endpoint retrieves over instead. " + "; ".join(errors),
    )


@app.post("/probe_corpus")
def post_probe_corpus(req: FetchCorpusRequest) -> dict:
    """Cheaply check whether the endpoint exposes a corpus, WITHOUT downloading it.

    Lets the frontend nudge the user toward "Use endpoint's documents" (the safe
    default) when a real corpus is reachable. Returns `{available, source}`; never
    raises for a missing corpus (a False answer is a valid result, not an error).
    """
    if not req.endpoint_url.lower().startswith(("http://", "https://")):
        return {"available": False, "source": None}
    base = req.endpoint_url.rstrip("/").rsplit("/", 1)[0]
    for path in ("/corpus", "/documents"):
        url = base + path
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                if 200 <= getattr(response, "status", 200) < 300:
                    return {"available": True, "source": url}
        except Exception:  # noqa: BLE001 - unreachable/404 just means "not available"
            continue
    return {"available": False, "source": None}


class GenerateTestsRequest(BaseModel):
    documents: str
    n: int = 10
    n_unanswerable: int = 2


@app.post("/generate_tests")
def post_generate_tests(req: GenerateTestsRequest) -> dict:
    """Auto-generate a {question, expected_answer} test set from documents (LLM).

    The returned pairs are an AI-written DRAFT for the user to review and edit.
    """
    if not req.documents.strip():
        raise HTTPException(status_code=400, detail="No documents provided.")
    from ragdx.testgen import generate_test_set

    try:
        cases = generate_test_set(req.documents, req.n, req.n_unanswerable)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - surface model/parse failures
        raise HTTPException(status_code=502, detail=f"Generation failed: {exc}") from exc
    return {"cases": cases}


@app.get("/sample", response_class=PlainTextResponse)
def get_sample() -> str:
    return SAMPLE.read_text(encoding="utf-8")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB / "index.html")


app.mount("/web", StaticFiles(directory=WEB), name="web")
