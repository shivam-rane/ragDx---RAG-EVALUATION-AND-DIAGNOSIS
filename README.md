# ragdx

**Diagnose *why* each RAG answer failed.** ragdx is not a scorer — it doesn't
hand you a single number. For every answer your RAG pipeline produced, it decides
pass/fail and, on failure, **localizes the blame to exactly one stage** so you
know whether to fix your *retriever* or your *model*.

## The idea

One LLM call judges each answer on four signals — is the needed info
**reachable** in the retrieved chunks, is the answer **faithful** (grounded) to
them, is it **correct**, is it **complete** — and a deterministic tree turns
those into a single verdict (order matters; the first failing check wins):

```
not reachable  ──▶ retrieval_miss       (retrieval)  the info is in no chunk
not faithful   ──▶ generation_failure   (generation) answer not grounded / invented
not correct    ──▶ retrieval_noise      (retrieval)  info was there, model got distracted
not complete   ──▶ incomplete           (depth)      correct but only partial
else           ──▶ healthy              (none)
```

| Verdict | Stage | Fix |
| --- | --- | --- |
| `retrieval_miss` | retrieval | Fix retrieval: chunking, embeddings, or top-k. Prompt/model changes won't help. |
| `retrieval_noise` | retrieval | Fix ranking: add a reranker or relevance filter. |
| `generation_failure` | generation | Fix generation: tighten the prompt or change the model. |
| `incomplete` | depth | Increase retrieval depth (top-k) or prompt for full coverage. |
| `healthy` | none | Nothing to fix. |

The payoff is the headline: *"7 of 9 failures are retrieval-side — your retriever
is the bottleneck, not your model."*

## Install

```bash
pip install -e .                 # core
pip install -e ".[dev,web]"      # + tests (dev) and the web UI / API (web)
```

Requires Python 3.10+.

## Configure

ragdx talks to **any OpenAI-compatible endpoint** (hosted or local) via the
`openai` SDK. Copy `.env.example` to `.env` and set `RAGDX_BASE_URL`,
`RAGDX_API_KEY`, `RAGDX_MODEL`, `RAGDX_API_STYLE` (`OPENAI_*` accepted as a
fallback). The file has commented examples for a hosted API, Ollama, and vLLM.

## Run it — three ways

```bash
# 1. Verify your config: one tiny call, prints OK or the exact error + fix.
ragdx check

# 2. Diagnose a file of traces; exits nonzero if any failed (handy for CI).
ragdx eval data/sample_traces.json
ragdx eval traces.json --out report.md --json report.json

# 3. Explore in the browser (the RAG·DX web instrument).
uvicorn server:app --port 8000      # then open http://localhost:8000/
```

`ragdx eval` prints a color-coded report (verdict, which stage is at fault, why +
fix, generated vs expected, and the retrieved chunks with the answer-bearing one
marked) and writes Markdown/JSON exports with `--out` / `--json`. The web app
(`server.py` + `web/`) renders the same diagnosis from a textarea or file upload,
with a config readout and connection check — it calls the same pipeline, so it
never re-judges.

There's also `ragdx demo` for a fully *live* run (retrieve with TF-IDF, generate,
then diagnose) over a knowledge base — see `ragdx demo --help`.

## Trace format

Input is a **JSON array of traces**. Each trace:

```json
{
  "id": "annual-leave-count",
  "question": "How many paid annual leave days do full-time employees get?",
  "expected_answer": "20 paid annual leave days per year.",
  "retrieved_chunks": [
    {"text": "Annual leave must be requested two weeks in advance.", "score": 0.39}
  ],
  "generated_answer": "Full-time employees get 15 paid annual leave days per year."
}
```

- `question` — the user's question.
- `expected_answer` — the reference answer.
- `retrieved_chunks` — the chunks your pipeline retrieved and fed the generator,
  each `{text, score}` (scores are shown in the report; plain strings also work).
- `generated_answer` — what your generator produced.

Field aliases are accepted (`query`, `contexts`/`retrieved`, `response`), so many
existing eval dumps load without reshaping. See `data/sample_traces.json` for six
worked HR-policy examples spanning every verdict.

## Diagnose your own RAG system

You don't have to hand-write trace JSON. Give ragdx two functions from your own
stack and it drives them over your test cases, captures the traces, and
diagnoses them. **ragdx calls your functions — it never owns your vector DB,
embeddings, or model.**

```python
from ragdx.capture import capture_and_diagnose
from ragdx.pipeline import summarize
from ragdx.report import print_report

def retrieve(question):            # YOUR retriever
    hits = my_vectorstore.search(question, k=5)
    return [{"text": h.text, "score": h.score} for h in hits]   # str | dict | object

def generate(question, chunks):    # YOUR generator (chunks = the items retrieve returned)
    return my_llm(build_prompt(question, chunks))

cases = [{"question": "...", "expected_answer": "..."}]   # or a JSON/JSONL path
results = capture_and_diagnose(cases, retrieve, generate, k=5)
print_report(results, summarize(results))
```

That's the whole interface — **it works for any pipeline because ragdx only calls
your two functions.** `retrieve(question)` returns chunks (plain strings, or
objects/dicts with a text field and an optional `score` — ragdx normalizes them);
`generate(question, chunks)` is handed back **the same top-k items `retrieve`
returned** and returns the answer string (use `from ragdx.capture import chunk_text`
to pull text from any chunk shape). Capture runs with bounded concurrency,
preserves order, and turns a per-case error into a captured trace rather than
crashing the batch. See `examples/capture_generic.py` for a runnable end-to-end.

**Writing the test set.** `cases` is a list of `{question, expected_answer}` (or a
JSON/JSONL path). Keep expected answers **tight and specific**, use **representative
real queries**, and include some questions your knowledge base **cannot** answer —
those exercise `retrieval_miss`. See `data/cases_template.json` for an annotated
starting point.

**Or auto-generate the test set from your documents.** Point an LLM at your source
docs and it writes the `{question, expected_answer}` pairs for you — including
deliberately *unanswerable* probes to test retrieval:

```bash
ragdx gen-testset --docs ./handbook.md --out cases.json   # a file or a directory
# skim/edit cases.json (recommended — see note below), then run it against your RAG:
ragdx run --url http://localhost:8100/ask --cases cases.json
```

`ragdx run` accepts either `--url` (a RAG endpoint that takes `{question}` and returns
`{chunks, answer}`) or `--module` (a Python `(retrieve_fn, generate_fn)` factory). The
**same flow is in the web app** under the *Live endpoint* tab: paste your docs →
*Generate test set* → edit → *Run diagnosis*.

> Review the generated set before running. Probe quality depends on the model — a
> weak model may label a *covered* topic "unanswerable" (which then shows up as
> `retrieval_noise`, not `retrieval_miss`). Use a stronger model for generation with
> `gen-testset --model …`, and skim the unanswerable probes to confirm they're really
> outside your corpus.

Prefer to split capture from diagnosis? `capture_traces(...)` returns `Trace`
objects, and `capture_records(...)` returns raw dicts you can dump to a file and
diagnose later with `ragdx eval`.

**From the CLI** — put `retrieve`/`generate` (or `retrieve_fn`/`generate_fn`) in
a module, then:

```bash
ragdx capture --cases cases.json --module mymodule --out traces.json   # capture only
ragdx run     --cases cases.json --module mymodule                     # capture + diagnose
```

`--module mymodule` imports `mymodule.py` from the current directory; use
`--module mymodule:make` if you expose a factory returning `(retrieve_fn, generate_fn)`.

### Framework shortcuts

If you use LangChain or LlamaIndex, thin adapters build the two functions for you
(optional deps — installed only if you use them):

```python
from ragdx.integrations.langchain import from_langchain
retrieve_fn, generate_fn = from_langchain(retriever, chain)     # chain has .invoke

from ragdx.integrations.llamaindex import from_llamaindex
retrieve_fn, generate_fn = from_llamaindex(query_engine)        # has .retrieve + .query
```

Then pass them to `capture_and_diagnose` exactly as above. See
`examples/capture_langchain.py` and `examples/capture_llamaindex.py`. These are
shortcuts over the same generic path — nothing the adapters do is privileged.

## Develop

```bash
pip install -e ".[dev]"
pytest        # the core (verdict tree, normalization, parsing, pipeline, report, cli) runs offline
```

## Layout

```
src/ragdx/
  models.py      Trace / Judgment / Verdict / Result / RetrievedChunk (+ from_raw aliasing, scored chunks)
  judge.py       JUDGE_PROMPT + diagnose(trace) -> Judgment   (the single-call core)
  verdict.py     compute_verdict() tree + VERDICT_META + fault_stage()
  retrieval.py   TF-IDF Retriever (default) with an optional remote-embeddings path
  pipeline.py    run_trace_dicts / run_traces / run_live / summarize (bounded concurrency, never crashes)
  capture.py     capture_traces / capture_records / capture_and_diagnose (drive YOUR retrieve/generate)
  integrations/  optional thin adapters: from_langchain(), from_llamaindex()
  llm.py         chat() over any OpenAI-compatible endpoint + extract_json()
  config.py      env-based Settings (base_url / api_key / model / api_style)
  report.py      rich terminal report + to_markdown / to_json + chunk_items()
  cli.py         `ragdx eval` / `capture` / `run` / `demo` / `check` / `version`
server.py              FastAPI adapter: /config /check /diagnose, serves web/
examples/              capture_generic.py + capture_langchain/llamaindex.py stubs
web/                   RAG·DX web instrument (index.html / styles.css / app.js)
data/sample_traces.json   six HR-policy traces, one per verdict
```
