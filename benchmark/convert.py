"""Convert raw dataset rows into ragdx traces + aligned human labels.

Reads benchmark/raw.json + benchmark/mapping.json (from fetch_dataset.py) and
writes:
  - benchmark/traces.json : ragdx input  [{question, expected_answer,
                            retrieved_chunks:[{text,score}], generated_answer}]
  - benchmark/labels.json : the original human label per row, aligned by index.

Standalone:  python benchmark/convert.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _get(row, col):
    return row.get(col) if col else None


def _chunk_from(item):
    """One retrieved item -> {text, score}. score is null when absent."""
    if isinstance(item, dict):
        text = item.get("text") or item.get("content") or item.get("passage") or str(item)
        score = item.get("score")
        return {"text": str(text), "score": score if isinstance(score, (int, float)) else None}
    return {"text": str(item), "score": None}


def _to_chunks(context):
    """Context field -> list of retrieved_chunks. List => many chunks; str => one."""
    if context is None or context == "":
        return []
    if isinstance(context, (list, tuple)):
        return [_chunk_from(item) for item in context if str(item).strip()]
    return [{"text": str(context), "score": None}]


def _reference_text(reference):
    """Reference/ground-truth field -> a single string (datasets vary: str or list)."""
    if reference is None:
        return None
    if isinstance(reference, (list, tuple)):
        parts = [str(x) for x in reference if str(x).strip()]
        return parts[0] if parts else None  # take the first gold answer
    text = str(reference).strip()
    return text or None


def to_traces_and_labels(rows, mapping):
    """Two modes, auto-selected by whether a reference column was detected:

    * GOLD mode (reference present): expected_answer = the dataset's reference;
      ragdx scores the full verdict against a real gold answer.
    * FAITHFULNESS mode (no reference, e.g. RAGTruth): there is no gold answer.
      We do NOT fabricate one from the output — that would neuter the
      correctness check and bias the judge toward 'faithful'/'healthy'. We leave
      expected_answer blank and let score.py read ragdx's `faithful` grounding
      judgment, which needs no reference.
    """
    has_reference = bool(mapping.get("reference"))
    traces, labels = [], []
    for i, row in enumerate(rows):
        question = _get(row, mapping["question"])
        generated = _get(row, mapping["generated_answer"])
        context = _get(row, mapping["context"])
        label = _get(row, mapping["label"])

        if has_reference:
            expected = _reference_text(_get(row, mapping["reference"])) or ""
        else:
            expected = ""  # faithfulness mode: no gold answer, do not fake one

        traces.append({
            "id": str(row.get("id", i)),
            "question": str(question or ""),
            "expected_answer": str(expected),
            "retrieved_chunks": _to_chunks(context),
            "generated_answer": str(generated or ""),
        })
        labels.append(label)
    return traces, labels


def run(out_dir="benchmark"):
    out = Path(out_dir)
    raw = json.loads((out / "raw.json").read_text(encoding="utf-8"))
    mapping = json.loads((out / "mapping.json").read_text(encoding="utf-8"))
    traces, labels = to_traces_and_labels(raw["rows"], mapping)

    (out / "traces.json").write_text(
        json.dumps(traces, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out / "labels.json").write_text(
        json.dumps(labels, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    mode = "gold (dataset reference)" if mapping.get("reference") else "faithfulness (no reference; scored on grounding)"
    print(f"Wrote {len(traces)} traces and {len(labels)} labels. Mode: {mode}.")
    return len(traces)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert raw rows to ragdx traces.")
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent))
    args = parser.parse_args()
    run(out_dir=args.out_dir)
