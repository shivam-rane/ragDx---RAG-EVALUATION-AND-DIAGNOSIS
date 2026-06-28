# ragdx benchmark

Measures how often ragdx's verdicts **agree with human-annotated labels** on a
real, public RAG-evaluation dataset. It validates the diagnosis engine against
ground truth. It is a **separate harness** — it imports the existing engine
read-only and changes none of its logic.

## What it measures

For each row: a question, the retrieved context, a model-generated answer, and a
**human label** (typically faithful vs hallucinated). The harness runs ragdx on
the row and checks whether ragdx's verdict, collapsed to the dataset's coarser
taxonomy, matches the human label. It reports **overall agreement %**, a
**confusion matrix** (ragdx verdict × human label), and **5 disagreement
examples** with the judge's rationale so you can see *why* they differ.

## Pipeline

```
fetch_dataset.py  ->  raw.json + mapping.json   (download a slice; PRINT schema; infer fields)
convert.py        ->  traces.json + labels.json (map rows to ragdx traces; keep human labels)
score.py          ->  (stdout)                  (run ragdx; agreement %, confusion, disagreements)
```

Datasets are tried in order, first that loads cleanly wins:
`wandb/RAGTruth-processed` → `PatronusAI/HaluBench` → `explodinggradients/amnesty_qa`.
Field names are **detected and printed, never assumed** — verify the printed
mapping for your dataset.

## Two scoring modes (auto-selected)

`fetch_dataset.py` records whether it detected a **reference/gold-answer** column.
`score.py` uses that to pick a mode:

### Faithfulness mode — no gold answer (e.g. RAGTruth)

RAGTruth has no reference answer; its signal is **hallucination** — whether the
generated answer is grounded in the context. That is exactly ragdx's `faithful`
judgment, which needs **no** gold answer. So we do **not** fabricate
`expected_answer` from the output (that would neuter the correctness check and
bias the judge toward "faithful"/"healthy"). `convert.py` leaves
`expected_answer` blank and `score.py` predicts directly from grounding:

| ragdx signal | prediction |
| --- | --- |
| `judgment.faithful == False` | **UNFAITHFUL** (hallucinated) |
| `judgment.faithful == True` | **FAITHFUL** |

Verdict view of the same thing: `faithful=false` surfaces as `generation_failure`
(or `retrieval_miss` when the invented content is also absent from context);
`healthy` / `incomplete` / `retrieval_noise` all have `faithful=true` → FAITHFUL.

The human label `hallucination_labels_processed` (`evident_conflict`,
`baseless_info`) is **UNFAITHFUL** if any flag is nonzero, else **FAITHFUL**.

### Gold mode — reference present (e.g. HaluBench, RAGAS)

When a reference answer exists, `expected_answer` = that reference and we use the
full verdict: `healthy`/`incomplete` → FAITHFUL/OK, everything else → UNFAITHFUL/FAIL.

**Excluded categories.** Labels ragdx doesn't model — *abstention / correct
refusal* — and any unparsable label, plus ragdx `error` rows, are dropped from
scoring and counted.

## Why we report precision/recall, not just agreement

The data is **class-imbalanced** — mostly faithful. A model that called
everything "faithful" would score ~80% raw agreement while catching **zero**
hallucinations. So the headline metric is **recall on the hallucination class**
(of the real hallucinations, how many ragdx caught) alongside precision; overall
agreement is reported but flagged as misleading on its own.

## Why agreement won't be 100%

1. **Taxonomy mismatch.** ragdx makes a finer retrieval-vs-generation distinction
   than a binary faithful/hallucinated label; collapsing loses information, and
   edge cases (e.g. a faithful-but-incomplete answer) fall on different sides.
2. **Unmodeled categories.** Datasets include cases ragdx isn't designed to label
   (abstention, multi-span partial hallucination); those are excluded, but
   borderline ones still cause disagreement.
3. **Judge variance.** ragdx's verdict comes from an LLM judge; a small/free model
   adds noise. Agreement is a validation signal, not a pass/fail gate.

## Run it

```bash
pip install -e ".[benchmark]"     # adds 'datasets'; not a core dependency
ragdx benchmark --n 20            # end-to-end: fetch -> convert -> score
```

Or run the stages individually:

```bash
python benchmark/fetch_dataset.py --n 20
python benchmark/convert.py
python benchmark/score.py
```

Keep `--n` small (20–40) to respect free-model rate limits — scoring makes one
LLM judge call per row through the normal ragdx pipeline.

## TODO before publishing

**Re-run the 120b benchmark on the current engine** to refresh the headline
number and make the judge comparison controlled. The published gpt-oss-120b
figures (81.7% agreement / 0.70 F1, confusion 36/4/7/13) predate the
abstention-routing fix; the local qwen2.5:7b figures (73.3% / 0.11 F1) are
post-fix. So the on-page "judge model matters" comparison is **indicative, not
controlled** — both the judge *and* the engine version differ between the two
rows. Re-running gpt-oss-120b on the current engine makes it a clean
"only the judge differs" comparison and refreshes the headline. **Requires API
access** (no local model is strong enough to be the judge — see the 7b result).

### One-step refresh (gated on an API key)

`benchmark/run_120b.py` re-scores the **same cached 60 traces** on the current
engine with a hosted gpt-oss-120b judge — only the judge changes, so it's a
controlled comparison. It runs **only when `RAGDX_BENCH_API_KEY` is set**; with
no key it prints an error and exits (code 2) without touching the local model,
and it refuses (code 3) if the resolved endpoint looks local. It never silently
falls back to qwen2.5:7b.

```powershell
# PowerShell
$env:RAGDX_BENCH_API_KEY = "sk-or-..."        # OpenRouter key
.venv\Scripts\python.exe benchmark\run_120b.py
```

```bash
# bash
RAGDX_BENCH_API_KEY=sk-or-... .venv/bin/python benchmark/run_120b.py
```

Defaults (override via env): `RAGDX_BENCH_BASE_URL=https://openrouter.ai/api/v1`,
`RAGDX_BENCH_MODEL=openai/gpt-oss-120b`, `RAGDX_BENCH_N=60`. It writes
`benchmark/metrics_120b_current_engine.json` (+ `scored_…`) and prints a
`METRICS_JSON {...}` line. Note: OpenRouter's free tier (`:free` model ids) caps
~50 requests/day, so for n=60 use a paid model id or set `RAGDX_BENCH_N=50`.

After it runs, update the benchmark page with the new numbers — the headline
metrics/confusion matrix and the gpt-oss-120b row in "judge model matters" — and
drop the "prior engine" tag, since both rows are then the current engine.
