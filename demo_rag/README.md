# demo_rag — a standalone RAG service to diagnose

This is **not part of ragdx**. It's a tiny, self-contained HR-policy RAG service —
the kind of "real system" you'd point ragdx at. It has its own retrieval and
generation and imports nothing from the `ragdx` package.

## What it does

- **TF-IDF retrieval** over a built-in corpus of 12 short HR-policy documents
  (`corpus.py`).
- **Generation** with the configured OpenAI-compatible model (reads the same
  `RAGDX_*` / `OPENAI_*` env as ragdx, so your existing `.env` just works).
- The corpus **deliberately omits** several topics (executive compensation,
  equity/stock options, severance, sabbaticals, tuition reimbursement, …), so
  questions about them retrieve only irrelevant chunks — a natural
  **retrieval miss** when diagnosed.

## Run it (on its own port)

```bash
uvicorn demo_rag.app:app --port 8100
```

Run from the repo root with the project's venv (it reuses ragdx's already-installed
deps: `fastapi`, `uvicorn`, `openai`, `scikit-learn`). Keep ragdx's own web app on
8000 and this on 8100 — they don't collide.

## Endpoints

```
GET  /health   -> {"status":"ok","documents":12,"model":"...","endpoint_configured":true}

POST /ask
  body:   {"question": "How many vacation days do employees get?"}
  reply:  {"chunks": [{"text": "...", "score": 0.41}, ...], "answer": "20 days per year."}
```

```bash
curl -s http://127.0.0.1:8100/health
curl -s -X POST http://127.0.0.1:8100/ask -H "Content-Type: application/json" \
  -d '{"question":"How many vacation days do employees get?"}'
```

## Diagnose it with ragdx

`demo_rag.ragdx_client:make_pipeline` adapts the `/ask` endpoint to the
`(retrieve_fn, generate_fn)` pair ragdx expects:

```bash
# terminal 1
uvicorn demo_rag.app:app --port 8100

# terminal 2 — write some cases (include questions the corpus can't answer), then:
ragdx run --cases data/cases_template.json --module demo_rag.ragdx_client:make_pipeline
```

`data/cases_template.json` already includes a "CEO's annual salary" question — the
corpus has no such document, so ragdx should localize that one to `retrieval_miss`.
Point at a non-default host/port with `DEMO_RAG_URL=http://host:port`.
