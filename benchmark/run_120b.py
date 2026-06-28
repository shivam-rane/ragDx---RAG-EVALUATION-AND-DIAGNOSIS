"""Gated re-run of the benchmark with a hosted gpt-oss-120b judge.

Re-scores the SAME cached benchmark/traces.json on the CURRENT engine, swapping
only the judge to a capable API model — a controlled "only the judge differs"
comparison that also refreshes the headline number.

SAFETY: this judges through a paid/hosted API, so it runs ONLY when
``RAGDX_BENCH_API_KEY`` is set. With no key it prints an error and exits without
running — it never silently falls back to the local qwen2.5:7b model. It also
refuses if the resolved endpoint looks local, and validates the key with one
cheap call before spending a full run.

Run (PowerShell):
    $env:RAGDX_BENCH_API_KEY = "sk-or-..."
    .venv\\Scripts\\python.exe benchmark\\run_120b.py

Run (bash):
    RAGDX_BENCH_API_KEY=sk-or-... .venv/bin/python benchmark/run_120b.py

Overridable via env:
    RAGDX_BENCH_BASE_URL  (default https://openrouter.ai/api/v1)
    RAGDX_BENCH_MODEL     (default openai/gpt-oss-120b)
    RAGDX_BENCH_N         (default 60)
    RAGDX_BENCH_TAG       (default 120b_current_engine)
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmark"
sys.path.insert(0, str(BENCH))
sys.path.insert(0, str(ROOT / "src"))

# --- Gate 1: require an explicit, dedicated API key -------------------------
API_KEY = os.environ.get("RAGDX_BENCH_API_KEY", "").strip()
if not API_KEY:
    sys.stderr.write(
        "RAGDX_BENCH_API_KEY is not set.\n"
        "This script judges with a hosted gpt-oss-120b and will NOT fall back "
        "to the local model. Set the key and re-run:\n"
        '  PowerShell: $env:RAGDX_BENCH_API_KEY="sk-or-..."; '
        ".venv\\Scripts\\python.exe benchmark\\run_120b.py\n"
        "  bash:       RAGDX_BENCH_API_KEY=sk-or-... "
        ".venv/bin/python benchmark/run_120b.py\n"
    )
    sys.exit(2)

BASE_URL = os.environ.get("RAGDX_BENCH_BASE_URL", "https://openrouter.ai/api/v1").strip()
MODEL = os.environ.get("RAGDX_BENCH_MODEL", "openai/gpt-oss-120b").strip()
N = int(os.environ.get("RAGDX_BENCH_N", "60"))
tag = os.environ.get("RAGDX_BENCH_TAG", "120b_current_engine").strip()

# Point the engine at the hosted judge. Set os.environ EXPLICITLY (not via .env)
# — config._load_dotenv uses setdefault, so these already-set values win and the
# local Ollama .env can never take over.
os.environ["RAGDX_BASE_URL"] = BASE_URL
os.environ["RAGDX_API_KEY"] = API_KEY
os.environ["RAGDX_MODEL"] = MODEL
os.environ["RAGDX_API_STYLE"] = "openai"

from ragdx.config import get_settings  # noqa: E402

get_settings.cache_clear()
s = get_settings()

# --- Gate 2: refuse anything that resolves to a local endpoint --------------
_LOCAL_MARKERS = ("localhost", "127.0.0.1", "0.0.0.0", "11434", "ollama")
if any(m in s.base_url.lower() for m in _LOCAL_MARKERS) or not s.base_url:
    sys.stderr.write(
        f"Refusing to run: resolved base_url looks local or empty ({s.base_url!r}). "
        "This script is for a hosted judge only.\n"
    )
    sys.exit(3)

# --- Gate 3: preflight one cheap call so a bad key/model fails fast ----------
from ragdx.llm import LLMError, chat  # noqa: E402

sys.stderr.write(f"Preflight: {s.model} @ {s.base_url} ...\n")
try:
    chat("Reply with exactly: ok")
except LLMError as exc:
    sys.stderr.write(f"API preflight failed — not running the benchmark.\n{exc}\n")
    sys.exit(4)

# --- Build the N-row subset from the SAME cached traces ---------------------
# Re-scoring the identical traces on the current engine means the ONLY change
# vs the local 7b result is the judge -> a controlled comparison.
sub = BENCH / "_subset_run_120b"
sub.mkdir(exist_ok=True)
traces = json.loads((BENCH / "traces.json").read_text(encoding="utf-8"))[:N]
labels = json.loads((BENCH / "labels.json").read_text(encoding="utf-8"))[:N]
(sub / "traces.json").write_text(json.dumps(traces), encoding="utf-8")
(sub / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
shutil.copy(BENCH / "mapping.json", sub / "mapping.json")
shutil.copy(BENCH / "raw.json", sub / "raw.json")

import score  # noqa: E402

sys.stderr.write(f"Judging {N} traces with {s.model} (current engine) ...\n")
m = score.run(out_dir=str(sub))

tp, fp, fn, tn = m["tp"], m["fp"], m["fn"], m["tn"]


def _ratio(a, b):
    return round(a / b, 3) if b else None


out = {
    "tag": tag,
    "model": s.model,
    "base_url": s.base_url,
    "engine": "current",
    "n": N,
    "agreement_pct": round(m["agreement_pct"], 1),
    "f1": round(m["f1"], 3),
    "scored": m["scored"],
    "excluded": m["excluded"],
    "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    "precision": _ratio(tp, tp + fp),
    "recall": _ratio(tp, tp + fn),
}
(BENCH / f"metrics_{tag}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
shutil.copy(sub / "scored.json", BENCH / f"scored_{tag}.json")
shutil.rmtree(sub, ignore_errors=True)
print("METRICS_JSON " + json.dumps(out))
if out["scored"] < N:
    sys.stderr.write(
        f"NOTE: only {out['scored']}/{N} rows scored ({out['excluded']} excluded — "
        "API errors/rate limits count here). Re-check before publishing.\n"
    )
