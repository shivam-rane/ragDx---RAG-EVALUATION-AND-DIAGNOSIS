"""Re-score the cached benchmark/traces.json with the current judge model and
print per-class metrics. Drives the EXISTING benchmark/score.py — changes no
engine logic. Usage: python scripts/bench_run.py <tag>
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmark"))

from ragdx.config import get_settings  # noqa: E402

get_settings.cache_clear()
import score  # noqa: E402

tag = sys.argv[1] if len(sys.argv) > 1 else "run"
m = score.run(out_dir=str(ROOT / "benchmark"))

tp, fp, fn, tn = m["tp"], m["fp"], m["fn"], m["tn"]


def _ratio(num, den):
    return round(num / den, 3) if den else None


out = {
    "tag": tag,
    "model": get_settings().model,
    "agreement_pct": round(m["agreement_pct"], 1),
    "f1": round(m["f1"], 3),
    "scored": m["scored"],
    "excluded": m["excluded"],
    "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    # positive class = UNFAITHFUL (hallucination)
    "UNFAITHFUL_precision": _ratio(tp, tp + fp),
    "UNFAITHFUL_recall": _ratio(tp, tp + fn),
    # negative class = FAITHFUL
    "FAITHFUL_precision": _ratio(tn, tn + fn),
    "FAITHFUL_recall": _ratio(tn, tn + fp),
}

bench = ROOT / "benchmark"
shutil.copy(bench / "scored.json", bench / f"scored_{tag}.json")
(bench / f"metrics_{tag}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("METRICS_JSON " + json.dumps(out))
