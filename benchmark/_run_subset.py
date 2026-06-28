"""Score a SUBSET of the cached benchmark traces with the local judge.

Drives the existing benchmark/score.py read-only (no engine changes). Scores
traces.json[:N] / labels.json[:N] in a temp subdir so the cached 60-row set
stays intact for a later larger run. Runs sequentially (pipeline concurrency
forced to 1) to stay gentle on a memory/VRAM-constrained machine.

Usage: python benchmark/_run_subset.py <N> <tag>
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

N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
tag = sys.argv[2] if len(sys.argv) > 2 else f"7b_local_n{N}"

# Load .env so RAGDX_* (model/base_url) are set before settings are read.
for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, _, v = line.partition("=")
        os.environ.setdefault(k.strip(), v.strip().strip("'\""))

# Build the N-row subset in a temp subdir (keep the cached full set untouched).
sub = BENCH / "_subset_run"
sub.mkdir(exist_ok=True)
traces = json.loads((BENCH / "traces.json").read_text(encoding="utf-8"))[:N]
labels = json.loads((BENCH / "labels.json").read_text(encoding="utf-8"))[:N]
(sub / "traces.json").write_text(json.dumps(traces), encoding="utf-8")
(sub / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
shutil.copy(BENCH / "mapping.json", sub / "mapping.json")
shutil.copy(BENCH / "raw.json", sub / "raw.json")

# Gentle: force sequential judging (one Ollama call at a time) regardless of the
# pipeline's default 4 workers — keeps a single GPU context, no VRAM spike.
import ragdx.pipeline as pl  # noqa: E402

pl._map_ordered.__defaults__ = (1,)

from ragdx.config import get_settings  # noqa: E402

get_settings.cache_clear()
import score  # noqa: E402

m = score.run(out_dir=str(sub))

tp, fp, fn, tn = m["tp"], m["fp"], m["fn"], m["tn"]


def _ratio(a, b):
    return round(a / b, 3) if b else None


out = {
    "tag": tag,
    "model": get_settings().model,
    "n": N,
    "agreement_pct": round(m["agreement_pct"], 1),
    "f1": round(m["f1"], 3),
    "scored": m["scored"],
    "excluded": m["excluded"],
    "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    "precision": _ratio(tp, tp + fp),  # of flagged, how many real
    "recall": _ratio(tp, tp + fn),     # of real, how many caught
}
(BENCH / f"metrics_{tag}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
shutil.copy(sub / "scored.json", BENCH / f"scored_{tag}.json")
print("METRICS_JSON " + json.dumps(out))
