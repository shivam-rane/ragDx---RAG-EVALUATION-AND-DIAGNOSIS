"""Score ragdx against the dataset's human labels.

Runs the EXISTING ragdx pipeline on benchmark/traces.json (it does not re-judge
or change any engine logic), then compares to the aligned human labels.

Two scoring modes, auto-selected from mapping.json (set by fetch_dataset.py):

  FAITHFULNESS mode  (no reference column detected, e.g. RAGTruth)
    The dataset's signal is hallucination = whether the answer is grounded in
    the context. That is exactly ragdx's `faithful` judgment, which needs NO
    gold answer. We predict:
        ragdx judgment.faithful == False   -> predicted UNFAITHFUL (hallucinated)
        ragdx judgment.faithful == True    -> predicted FAITHFUL
    (Verdict view: faithful=false surfaces as `generation_failure`, or
    `retrieval_miss` when the invented content is also absent from context;
    `healthy`/`incomplete`/`retrieval_noise` all have faithful=true -> FAITHFUL.)

  GOLD mode  (reference column detected, e.g. HaluBench / RAGAS)
    A real gold answer exists, so we use ragdx's full verdict:
        verdict in {healthy, incomplete}   -> FAITHFUL / OK
        otherwise                          -> UNFAITHFUL / FAIL

Human labels:
    dict of hallucination flags  -> UNFAITHFUL if any flag truthy, else FAITHFUL
    list/JSON-list of spans      -> UNFAITHFUL if non-empty, else FAITHFUL
    strings (PASS/faithful ...)  -> token matching
    abstention / unparsable      -> EXCLUDED (ragdx doesn't model these)

Because the data is class-imbalanced (mostly faithful), we report PRECISION and
RECALL on the HALLUCINATION (positive) class — not just overall agreement.

Standalone:  python benchmark/score.py
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from rich import box
from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table

from ragdx.abstention import ABSTAIN_TOKENS  # shared with the diagnosis engine
from ragdx.pipeline import run_trace_dicts  # the existing diagnosis engine

console = Console()

_OK_TOKENS = (
    "no hallucinat", "not hallucinat", "non-hallucinat", "faithful", "supported",
    "correct", "consistent", "pass", "grounded", "true", "entailment",
)
_FAIL_TOKENS = (
    "hallucinat", "unfaithful", "unsupported", "incorrect", "contradict",
    "insufficient", "fail", "false", "not supported", "wrong",
)


def human_class(label):
    """Raw human label -> 'UNFAITHFUL' / 'FAITHFUL' / None(excluded)."""
    if isinstance(label, dict):  # hallucination flags: any truthy => unfaithful
        return "UNFAITHFUL" if any(bool(v) for v in label.values()) else "FAITHFUL"
    if isinstance(label, (list, tuple)):  # span annotations: non-empty => unfaithful
        return "UNFAITHFUL" if len(label) > 0 else "FAITHFUL"

    s = str(label).strip()
    if s.startswith("[") and s.endswith("]"):  # JSON-encoded span list
        try:
            arr = json.loads(s)
            if isinstance(arr, list):
                return "UNFAITHFUL" if len(arr) > 0 else "FAITHFUL"
        except Exception:  # noqa: BLE001
            pass

    s = s.lower().replace("_", " ")
    if not s or s in ("none", "nan"):
        return None
    if any(t in s for t in ABSTAIN_TOKENS):
        return None
    if any(t in s for t in _OK_TOKENS):  # check OK first ("no hallucination")
        return "FAITHFUL"
    if any(t in s for t in _FAIL_TOKENS):
        return "UNFAITHFUL"
    return None


def predicted_class(result, mode):
    """ragdx Result -> 'UNFAITHFUL' / 'FAITHFUL' / None(excluded)."""
    if result.verdict.value == "error":
        return None  # engine could not judge -> exclude
    if mode == "faithfulness":
        # Direct grounding signal; independent of any (absent) gold answer.
        return "UNFAITHFUL" if result.judgment.faithful is False else "FAITHFUL"
    # gold mode: use the full verdict
    return "FAITHFUL" if result.verdict.value in ("healthy", "incomplete") else "UNFAITHFUL"


def _confusion_counts(rows):
    """2x2 predicted x human counts (positive class = UNFAITHFUL = hallucination)."""
    tp = sum(1 for r in rows if r["pred"] == "UNFAITHFUL" and r["human"] == "UNFAITHFUL")
    fp = sum(1 for r in rows if r["pred"] == "UNFAITHFUL" and r["human"] == "FAITHFUL")
    fn = sum(1 for r in rows if r["pred"] == "FAITHFUL" and r["human"] == "UNFAITHFUL")
    tn = sum(1 for r in rows if r["pred"] == "FAITHFUL" and r["human"] == "FAITHFUL")
    return tp, fp, fn, tn


def _dataset_label(repo: str) -> str:
    """Friendly name for the loaded dataset repo (for the header)."""
    r = (repo or "").lower()
    if "ragtruth" in r:
        return "RAGTruth"
    if "halubench" in r:
        return "HaluBench"
    if "amnesty" in r:
        return "Amnesty QA"
    return repo or "unknown"


def _confusion_table(tp, fp, fn, tn) -> Table:
    """The 2x2 confusion matrix as a clean rich table."""
    t = Table(
        box=box.SIMPLE_HEAVY, title="Confusion matrix", title_style="bold",
        title_justify="left",
    )
    t.add_column("", style="bold")
    t.add_column("human FAITHFUL", justify="right")
    t.add_column("human UNFAITHFUL", justify="right")
    t.add_row("pred FAITHFUL", str(tn), f"{fn}  [dim](FN, missed)[/dim]")
    t.add_row("pred UNFAITHFUL", f"{fp}  [dim](FP)[/dim]", f"{tp}  [dim](TP, caught)[/dim]")
    return t


def _summary_panel(
    *, repo, split, mode, judge_model, n_rows, n_scored, excluded, n_fai, n_unf,
    verdicts, agree, pct, tp, fp, fn, tn, precision, recall, f1,
) -> Panel:
    """One self-contained, screenshot-friendly panel with everything that matters."""
    mode_desc = (
        "real gold answer present - full verdict used"
        if mode == "gold"
        else "no gold answer - comparing on grounding / faithfulness"
    )
    src = f"[dim]({repo}, split: {split})[/dim]" if repo else ""

    header = Table.grid(padding=(0, 2))
    header.add_column(style="bold cyan", justify="right")
    header.add_column()
    header.add_row("Dataset", f"{_dataset_label(repo)}  |  Hugging Face  {src}")
    header.add_row("Scoring mode", f"{mode.upper()}  [dim]- {mode_desc}[/dim]")
    header.add_row("Judge model", f"[bold green]{judge_model}[/bold green]")
    header.add_row(
        "Rows",
        f"{n_rows} sampled / {n_scored} scored / "
        f"{excluded} excluded [dim](abstention/unparsable/error)[/dim]",
    )
    header.add_row("Human labels", f"{n_fai} faithful / {n_unf} hallucinated")
    header.add_row("ragdx verdicts", str(verdicts))

    metrics = Table.grid(padding=(0, 2))
    metrics.add_column(style="bold", justify="right")
    metrics.add_column(justify="right")
    metrics.add_column(style="dim")
    metrics.add_row("OVERALL AGREEMENT", f"{agree}/{n_scored} = {pct:.1f}%", "")
    metrics.add_row(
        "precision", f"{tp}/{tp + fp} = {precision:.2f}" if (tp + fp) else "n/a",
        "of flagged hallucinations, how many were real",
    )
    metrics.add_row(
        "recall", f"{tp}/{tp + fn} = {recall:.2f}" if (tp + fn) else "n/a",
        "of real hallucinations, how many were caught",
    )
    metrics.add_row("F1", f"{f1:.2f}", "")

    body = Group(
        header,
        "",
        Panel(
            metrics, title="Hallucination class (positive = UNFAITHFUL)",
            title_align="left", border_style="dim", padding=(0, 1),
        ),
        "",
        _confusion_table(tp, fp, fn, tn),
    )
    return Panel(
        body, title="[bold]ragdx vs human labels[/bold]",
        border_style="cyan", padding=(1, 2),
    )


def run(out_dir="benchmark", max_examples=5):
    out = Path(out_dir)
    traces = json.loads((out / "traces.json").read_text(encoding="utf-8"))
    labels = json.loads((out / "labels.json").read_text(encoding="utf-8"))
    mapping = json.loads((out / "mapping.json").read_text(encoding="utf-8"))
    if len(traces) != len(labels):
        raise ValueError("traces.json and labels.json are not aligned")

    # Dataset provenance recorded by fetch_dataset (repo/split) — for the header.
    repo, split = "", ""
    try:
        raw = json.loads((out / "raw.json").read_text(encoding="utf-8"))
        repo, split = raw.get("repo", ""), raw.get("split", "")
    except (OSError, ValueError):
        pass

    mode = "gold" if mapping.get("reference") else "faithfulness"
    from ragdx.config import get_settings
    judge_model = get_settings().model

    console.print(
        f"[dim]Running ragdx on {len(traces)} traces with judge "
        f"[bold]{judge_model}[/bold] ...[/dim]"
    )
    results = run_trace_dicts(traces)

    rows = []
    for trace, label, result in zip(traces, labels, results):
        rows.append({
            "question": trace["question"],
            "generated": trace["generated_answer"],
            "verdict": result.verdict.value,
            "faithful": result.judgment.faithful,
            "rationale": result.judgment.rationale,
            "label": label,
            "human": human_class(label),
            "pred": predicted_class(result, mode),
        })

    scored = [r for r in rows if r["human"] is not None and r["pred"] is not None]
    excluded = len(rows) - len(scored)
    agree = sum(1 for r in scored if r["pred"] == r["human"])
    pct = (100.0 * agree / len(scored)) if scored else 0.0
    n_unf = sum(1 for r in scored if r["human"] == "UNFAITHFUL")
    n_fai = sum(1 for r in scored if r["human"] == "FAITHFUL")

    tp, fp, fn, tn = _confusion_counts(scored)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    # Disagreement detail first (dimmed), so the clean summary panel lands last.
    missed = [r for r in scored if r["human"] == "UNFAITHFUL" and r["pred"] == "FAITHFUL"]
    overflag = [r for r in scored if r["human"] == "FAITHFUL" and r["pred"] == "UNFAITHFUL"]
    if missed:
        console.print(f"\n[dim]Missed hallucinations (false negatives): {len(missed)}[/dim]")
        for r in missed[:max_examples]:
            console.print(
                f"[dim]  - {str(r['generated'])[:96]}  "
                f"(ragdx faithful={r['faithful']} / {r['verdict']})[/dim]"
            )
    if overflag:
        console.print(
            f"[dim]False positives (faithful flagged as hallucinated): {len(overflag)}[/dim]"
        )
        for r in overflag[:max_examples]:
            console.print(
                f"[dim]  - {str(r['generated'])[:96]}  "
                f"(ragdx faithful={r['faithful']} / {r['verdict']})[/dim]"
            )

    console.print(
        _summary_panel(
            repo=repo, split=split, mode=mode, judge_model=judge_model,
            n_rows=len(rows), n_scored=len(scored), excluded=excluded,
            n_fai=n_fai, n_unf=n_unf,
            verdicts=dict(Counter(r["verdict"] for r in scored)),
            agree=agree, pct=pct, tp=tp, fp=fp, fn=fn, tn=tn,
            precision=precision, recall=recall, f1=f1,
        )
    )

    # Persist per-row results so disagreements can be inspected without re-running.
    (out / "scored.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )

    return {
        "mode": mode, "agreement_pct": pct, "precision": precision,
        "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "scored": len(scored), "excluded": excluded,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score ragdx vs human labels.")
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent))
    args = parser.parse_args()
    run(out_dir=args.out_dir)
