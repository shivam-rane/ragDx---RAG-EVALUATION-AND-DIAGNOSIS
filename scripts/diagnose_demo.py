#!/usr/bin/env python
"""Point ragdx at the LIVE demo RAG and diagnose it — terminal demo, screenshot-ready.

This drives the EXISTING engine end to end (it imports from src/, changes nothing
there). It uses the same live-capture path the web UI's /diagnose_live uses:

    from_http_endpoint(url)  ->  capture_and_diagnose(cases, retrieve, generate)

so what you see is exactly what the engine decided — it is never re-judged here.

Requirements
------------
* demo_rag must be running on :8100      ->  uvicorn demo_rag.app:app --port 8100
* an LLM endpoint must be configured for ragdx (RAGDX_BASE_URL / RAGDX_API_KEY).
* Recommended for the demo: a strong judge, e.g.
      RAGDX_MODEL=openai/gpt-oss-120b:free
  (demo_rag reads the same env, so the system-under-test answers with it too.)

Run
---
    python scripts/diagnose_demo.py
    python scripts/diagnose_demo.py --offline   # skip live generation, use saved set
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

# Force UTF-8 (replacing anything unencodable) so output never crashes when
# redirected to a file or pipe on Windows — same guard the CLI uses.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):  # not a reconfigurable TextIO
        pass

from rich import box
from rich.align import Align
from rich.console import Console, Group
from rich.panel import Panel
from rich.style import Style
from rich.table import Table
from rich.text import Text

from ragdx.capture import CAPTURE_ERROR_PREFIX, capture_and_diagnose
from ragdx.config import Settings
from ragdx.integrations.http import from_http_endpoint
from ragdx.pipeline import summarize
from ragdx.testgen import generate_test_set
from ragdx.verdict import VERDICT_META

ENDPOINT = "http://127.0.0.1:8100/ask"
CORPUS_URL = "http://127.0.0.1:8100/corpus"
HEALTH_URL = "http://127.0.0.1:8100/health"
FALLBACK = Path(__file__).resolve().parent / "demo_testset.json"
N_ANSWERABLE = 6
N_UNANSWERABLE = 2

# Verdict colors — kept consistent with the web UI (web/app.js VERDICT table),
# not the engine's VERDICT_META palette, per the demo's color spec.
WEB_COLOR = {
    "retrieval_miss": "#C2410C",      # orange  (retrieval)
    "retrieval_noise": "#B7791F",     # amber   (retrieval)
    "generation_failure": "#BE123C",  # crimson (generation)
    "incomplete": "#2563EB",          # blue    (depth)
    "healthy": "#0E8A5F",             # green
    "error": "#5C6773",
}
PASS, PARTIAL, DIM = "#0E8A5F", "#2563EB", "#5C6773"
TEXT, MUTED, ACCENT = "#E6EDF3", "#8A97A6", "#0E7C8B"

VERDICT_ORDER = [
    "retrieval_miss", "retrieval_noise", "generation_failure",
    "incomplete", "healthy", "error",
]

console = Console()


# --------------------------------------------------------------------------
# Small HTTP helpers (talk to the live demo RAG directly)
# --------------------------------------------------------------------------
def _get_json(url: str, timeout: float = 10.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def preflight() -> dict:
    """Confirm the demo RAG is up; exit with a clean message if not."""
    try:
        return _get_json(HEALTH_URL, timeout=5.0)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        console.print(
            Panel(
                Text(
                    f"The demo RAG is not reachable at {HEALTH_URL}\n({type(exc).__name__}: {exc})\n\n"
                    "Start it first:  uvicorn demo_rag.app:app --port 8100",
                    style=TEXT,
                ),
                title="[#BE123C]demo RAG offline[/]",
                border_style="#BE123C",
                padding=(1, 2),
            )
        )
        raise SystemExit(1)


# --------------------------------------------------------------------------
# Test set: generate from the endpoint's OWN corpus, fall back to a saved set
# --------------------------------------------------------------------------
def build_test_set(offline: bool) -> tuple[list[dict], str]:
    """Return (cases, source-description).

    Primary path pulls the endpoint's live corpus (/corpus) and asks the model to
    draft questions about it — proving the test set matches what the system serves.
    On any failure (or --offline) it loads the saved set, which is curated to match
    demo_rag's default corpus, so the demo stays clean and deterministic.
    """
    if not offline:
        try:
            docs = _get_json(CORPUS_URL, timeout=10.0).get("documents") or []
            if not docs:
                raise ValueError("endpoint returned an empty corpus")
            cases = generate_test_set(docs, n=N_ANSWERABLE, n_unanswerable=N_UNANSWERABLE)
            return cases[: N_ANSWERABLE + N_UNANSWERABLE], (
                f"generated {len(cases)} cases from the endpoint's live corpus (/corpus)"
            )
        except Exception as exc:  # noqa: BLE001 - generation is best-effort; fall back
            console.print(
                f"[{MUTED}]live generation unavailable ({type(exc).__name__}); "
                f"using saved test set[/]"
            )
    cases = json.loads(FALLBACK.read_text(encoding="utf-8"))
    return cases, f"loaded saved test set ({FALLBACK.name}, matched to the demo corpus)"


# --------------------------------------------------------------------------
# Rendering — built to screenshot well
# --------------------------------------------------------------------------
def render_header() -> None:
    console.print(
        Panel(
            Align.center(
                Text("RAG·DX — retrieval-vs-generation fault localization", style=f"bold {TEXT}")
            ),
            border_style=ACCENT,
            padding=(1, 2),
        )
    )


def render_setup(judge_model: str, testset_note: str) -> None:
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style=f"bold {ACCENT}", justify="left")
    grid.add_column(style=TEXT)
    grid.add_row("TARGET", f"live RAG endpoint  {ENDPOINT}")
    grid.add_row("JUDGE", judge_model)
    grid.add_row("MODE", "live capture -> diagnose (calling the RAG over HTTP, not reading a file)")
    grid.add_row("TESTSET", testset_note)
    console.print(grid)
    console.print()


def render_summary(summary: dict) -> None:
    counts = summary["counts"]
    table = Table(box=box.SIMPLE_HEAVY, show_edge=False, pad_edge=False)
    table.add_column("verdict", style=TEXT)
    table.add_column("n", justify="right", style=MUTED)
    for v in VERDICT_ORDER:
        n = counts.get(v, 0)
        if not n:
            continue
        table.add_row(Text(verdict_label(v), style=WEB_COLOR[v]), str(n))

    body = Group(
        Text(summary["headline"], style=f"bold {TEXT}"),
        Text(
            f"total {summary['total']}  ·  failures {summary['failures']}  ·  errors {summary['errors']}",
            style=DIM,
        ),
        "",
        table,
    )
    console.print(
        Panel(body, title="[bold]diagnosis · summary[/]", title_align="left",
              border_style="#232E3A", padding=(1, 2))
    )
    console.print()


def verdict_label(verdict_value: str) -> str:
    """Uppercase verdict label (matches the web UI tags), via the engine's metadata."""
    from ragdx.models import Verdict

    return VERDICT_META[Verdict(verdict_value)].label.upper()


def _stage_states(v: str):
    """Which stage carries the fault, mirroring web/app.js faultStates()."""
    c = WEB_COLOR.get(v, DIM)
    if v in ("retrieval_miss", "retrieval_noise"):
        return ("FAULT", c, True), ("not the cause", DIM, False)
    if v == "generation_failure":
        return ("pass", PASS, False), ("FAULT", c, True)
    if v == "incomplete":
        return ("partial", PARTIAL, False), ("pass", PASS, False)
    if v == "healthy":
        return ("pass", PASS, False), ("pass", PASS, False)
    return ("—", DIM, False), ("error", DIM, False)


def _stage_line(verdict_value: str) -> Text:
    retrieval, generation = _stage_states(verdict_value)
    t = Text()

    # Color carries the signal (consistent with the web UI); the faulted stage is
    # bold. ASCII only, so it renders identically piped, redirected, or on-screen.
    def seg(label: str, state) -> None:
        status, color, fault = state
        t.append(f"{label}  ", style=Style(color=color, bold=fault))
        t.append(status, style=Style(color=color, bold=fault))

    seg("RETRIEVAL", retrieval)
    t.append("    ->    ", style=DIM)
    seg("GENERATION", generation)
    return t


def _gen_expected(generated: str, expected: str):
    grid = Table.grid(expand=True, padding=(0, 3))
    grid.add_column(ratio=1, overflow="fold")
    grid.add_column(ratio=1, overflow="fold")
    grid.add_row(Text("GENERATED", style=MUTED), Text("EXPECTED", style=MUTED))
    grid.add_row(Text(generated or "(empty)", style=TEXT), Text(expected or "(empty)", style=TEXT))
    return grid


def render_case(index: int, result) -> None:
    v = result.verdict.value
    color = WEB_COLOR.get(v, DIM)
    meta = VERDICT_META[result.verdict]
    generated = result.trace.generated_answer or ""
    is_capture_err = generated.startswith(CAPTURE_ERROR_PREFIX)

    if v == "error" or is_capture_err:
        detail = generated if is_capture_err else (result.judgment.rationale or "diagnosis failed")
        console.print(
            Panel(
                Group(Text(result.trace.question, style=f"bold {TEXT}"), "",
                      Text(detail, style=DIM)),
                title=f"[bold]{index:02d}[/]  [#5C6773]ERROR[/]",
                title_align="left", border_style="#5C6773", padding=(1, 2),
            )
        )
        return

    body = Group(
        Text(result.trace.question, style=f"bold {TEXT}"),
        "",
        _stage_line(v),
        "",
        Text.assemble(("WHY  ", f"bold {MUTED}"), (meta.lead, TEXT)),
        Text.assemble(("FIX  -> ", f"bold {ACCENT}"), (meta.fix, TEXT)),
        "",
        _gen_expected(generated, result.trace.expected_answer),
    )
    console.print(
        Panel(
            body,
            title=f"[bold]{index:02d}[/]  [{color}]{verdict_label(v)}[/]",
            title_align="left", border_style=color, padding=(1, 2),
        )
    )


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose the live demo RAG with ragdx.")
    parser.add_argument(
        "--offline", action="store_true",
        help="Skip live test-set generation; use the saved set (deterministic demo).",
    )
    args = parser.parse_args()

    settings = Settings.from_env()
    render_header()
    if not settings.base_url:
        console.print(
            f"[#BE123C]No LLM endpoint configured for ragdx[/] — set RAGDX_BASE_URL / "
            "RAGDX_API_KEY (see .env.example) so the judge can run."
        )
        raise SystemExit(1)

    preflight()  # demo RAG must be up
    cases, testset_note = build_test_set(args.offline)
    render_setup(settings.model, testset_note)

    retrieve_fn, generate_fn = from_http_endpoint(ENDPOINT)
    with console.status(
        f"[{MUTED}]diagnosing {len(cases)} answers from the live endpoint…[/]", spinner="line"
    ):
        results = capture_and_diagnose(cases, retrieve_fn, generate_fn)
    summary = summarize(results)

    render_summary(summary)
    for i, result in enumerate(results, start=1):
        render_case(i, result)


if __name__ == "__main__":
    main()
