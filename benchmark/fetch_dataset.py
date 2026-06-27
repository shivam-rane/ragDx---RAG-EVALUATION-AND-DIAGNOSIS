"""Fetch a slice of a public, human-labeled RAG-evaluation dataset from the Hub.

Tries several datasets in order and uses whichever loads cleanly. It PRINTS the
schema (columns + one example row) and INFERS the field mapping heuristically —
it never assumes field names, because datasets vary.

Standalone:  python benchmark/fetch_dataset.py --n 20
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

# Candidate datasets, tried in order. (repo, optional config, candidate splits)
CANDIDATES = [
    ("wandb/RAGTruth-processed", None, ["train", "test"]),
    ("PatronusAI/HaluBench", None, ["test", "train"]),
    ("explodinggradients/amnesty_qa", "english_v3", ["eval"]),
    ("explodinggradients/amnesty_qa", "english_v2", ["eval"]),
]

# Heuristic column-name candidates (lowercased), in priority order.
QUESTION_COLS = ["question", "query", "prompt", "input", "user_input", "instruction"]
ANSWER_COLS = [
    "answer", "response", "generated_answer", "output", "prediction",
    "model_answer", "generation", "llm_answer", "candidate",
]
REFERENCE_COLS = [
    "ground_truth", "ground_truths", "reference_answer", "gold_answer",
    "expected_answer", "correct_answer", "answers", "reference",
]
CONTEXT_COLS = [
    "context", "contexts", "passage", "passages", "retrieved_contexts",
    "reference_contexts", "documents", "evidence", "knowledge",
    "source_documents", "source_info",
]
LABEL_COLS = [
    "label", "labels", "human_label", "annotation", "verdict", "quality",
    "hallucination", "is_hallucination", "faithfulness", "category", "class", "target",
]


def _load_datasets_lib():
    try:
        import datasets  # noqa: F401

        return datasets
    except ImportError as exc:  # pragma: no cover - exercised only without the dep
        raise SystemExit(
            "The 'datasets' library is required for the benchmark.\n"
            "Install it with:  pip install -e \".[benchmark]\""
        ) from exc


def _attempt(datasets, repo, config, split, n):
    ds = datasets.load_dataset(repo, config, split=split, streaming=True)
    rows = [dict(ex) for ex in itertools.islice(ds, n)]
    return rows


def load_slice(n=40):
    """Return (repo, split, rows). Raises RuntimeError if nothing loads."""
    datasets = _load_datasets_lib()
    errors = []
    for repo, config, splits in CANDIDATES:
        for split in splits:
            try:
                rows = _attempt(datasets, repo, config, split, n)
                if rows:
                    return repo, split, rows
            except Exception as exc:  # noqa: BLE001 - try the next candidate
                errors.append(f"  {repo} [{config or '-'}/{split}]: {type(exc).__name__}: {exc}")
    raise RuntimeError(
        "Could not load any candidate dataset. Attempts:\n" + "\n".join(errors)
    )


def print_schema(repo, split, rows):
    print(f"\nLoaded {len(rows)} rows from '{repo}' (split: {split}).")
    print("Columns:", list(rows[0].keys()))
    print("Example row:")
    print(json.dumps(rows[0], indent=2, default=str)[:1800])


def _first_present(columns, candidates):
    lower = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand in lower:
            return lower[cand]
    return None


def _label_rank(name):
    n = name.lower()
    if "hallucinat" in n:
        return 0
    if "faithful" in n:
        return 1
    if n in ("label", "labels", "human_label", "annotation", "verdict"):
        return 2
    if "label" in n or "annotat" in n:
        return 3
    if n in ("quality", "category", "class", "target", "is_hallucination"):
        return 4
    return 99


def _detect_label(rows, columns, used):
    """Pick the human-label column. Prefer faithfulness/hallucination columns,
    structured (dict/list) annotations, and columns with actual variance — so a
    constant column like quality='good' loses to real labels.
    """
    candidates = [c for c in columns if c not in used and _label_rank(c) < 99]
    if not candidates:
        return None

    def distinct(col):
        try:
            return len({json.dumps(r.get(col), default=str, sort_keys=True) for r in rows})
        except Exception:  # noqa: BLE001
            return 1

    def structured(col):
        return isinstance(rows[0].get(col), (dict, list))

    candidates.sort(
        key=lambda c: (
            _label_rank(c),
            0 if distinct(c) > 1 else 1,   # prefer columns with signal
            0 if structured(c) else 1,     # prefer dict/list annotations
            0 if "processed" in c.lower() else 1,
        )
    )
    return candidates[0]


def detect_mapping(rows):
    """Infer which columns hold question / context / answer / reference / label.

    Detection is order-sensitive (answer before reference, so a lone 'answer'
    column is treated as the model output, not the gold). Printed for inspection.
    """
    columns = list(rows[0].keys())
    used: set[str] = set()

    def pick(candidates):
        remaining = [c for c in columns if c not in used]
        col = _first_present(remaining, candidates)
        if col:
            used.add(col)
        return col

    mapping = {
        "question": pick(QUESTION_COLS),
        "generated_answer": pick(ANSWER_COLS),
        "reference": pick(REFERENCE_COLS),
        "context": pick(CONTEXT_COLS),
        "label": _detect_label(rows, columns, used),
    }
    return mapping


def run(n=40, out_dir="benchmark", verbose=False):
    repo, split, rows = load_slice(n)
    if verbose:
        print_schema(repo, split, rows)
    else:
        # Quiet default for clean screenshots; full schema is behind --verbose.
        print(f"Loaded {len(rows)} rows from '{repo}' (split: {split}).")
    mapping = detect_mapping(rows)
    if verbose:
        print("\nDetected field mapping (verify this!):")
        for k, v in mapping.items():
            print(f"  {k:17} <- {v}")

    missing = [k for k in ("question", "context", "generated_answer") if not mapping[k]]
    if missing:
        print(f"\n[warning] could not detect required field(s): {missing}")
    if not mapping["label"]:
        print("[warning] no human-label column detected - scoring will exclude all rows")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "raw.json").write_text(
        json.dumps({"repo": repo, "split": split, "rows": rows}, default=str, indent=2),
        encoding="utf-8",
    )
    (out / "mapping.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    return repo, mapping


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch a RAG-eval dataset slice.")
    parser.add_argument("--n", type=int, default=40)
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument(
        "--verbose", action="store_true",
        help="Print the full dataset schema and detected field mapping.",
    )
    args = parser.parse_args()
    run(n=args.n, out_dir=args.out_dir, verbose=args.verbose)
