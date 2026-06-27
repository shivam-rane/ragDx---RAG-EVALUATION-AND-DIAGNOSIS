"""Rendering and exporting diagnosis results.

`print_report` renders to the terminal with rich; `to_markdown` and `to_json`
produce portable exports. All three consume the same `(results, summary)` pair
that `pipeline.summarize` returns.
"""

from __future__ import annotations

import json
import sys

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

from ragdx.models import Result, Verdict
from ragdx.verdict import VERDICT_META, fault_stage

_CHUNK_PREVIEW = 160


def _truncate(text: str, n: int = _CHUNK_PREVIEW) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def chunk_items(r: Result) -> list[tuple[str, float | None]]:
    """The chunks to display: scored ones when available, else plain texts.

    Shared by the terminal report and the JSON/Markdown exporters.
    """
    if r.retrieved:
        return [(c.text, c.score) for c in r.retrieved]
    return [(t, None) for t in r.trace.chunks]


# --------------------------------------------------------------------------
# Terminal rendering (rich)
# --------------------------------------------------------------------------


def _stage_line(verdict: Verdict) -> str:
    """A 'retrieval ──▶ generation' line with the faulting stage marked."""
    meta = VERDICT_META[verdict]
    fault = fault_stage(verdict)
    if fault == "retrieval":
        return f"[{meta.color}][b]retrieval ⚠[/b][/] ──▶ [dim]generation[/dim]"
    if fault == "generation":
        return f"[dim]retrieval[/dim] ──▶ [{meta.color}][b]generation ⚠[/b][/]"
    if verdict is Verdict.HEALTHY:
        return "[#30a46c]retrieval ✓ ──▶ generation ✓[/]"
    return "[#6e6e6e]retrieval ──▶ generation (diagnosis errored)[/]"


def _result_panel(index: int, r: Result) -> Panel:
    meta = VERDICT_META[r.verdict]
    t = r.trace
    lines = [
        f"[b]Q:[/b] {escape(t.question)}",
        _stage_line(r.verdict),
        "",
        f"[b]Why:[/b] {escape(meta.lead)}",
        f"[b]Fix:[/b] {escape(meta.fix)}",
    ]
    if r.judgment.rationale:
        lines.append(f"[dim]Judge: {escape(r.judgment.rationale)}[/dim]")
    lines += [
        "",
        f"[b]Generated:[/b] {escape(t.generated_answer) or '[dim](empty)[/dim]'}",
        f"[b]Expected :[/b] {escape(t.expected_answer)}",
        "",
        "[b]Chunks:[/b]" if chunk_items(r) else "[b]Chunks:[/b] [dim](none)[/dim]",
    ]

    reachable = r.judgment.reachable_chunk
    for i, (text, score) in enumerate(chunk_items(r), start=1):
        holds = reachable == i
        bullet = "[#30a46c]►[/]" if holds else " "
        score_str = f"{score:.2f}" if score is not None else "  –  "
        tail = " [#30a46c]◀ holds the answer[/]" if holds else ""
        lines.append(
            f"  {bullet} [dim][{i}][/dim] [cyan]{score_str}[/cyan]  "
            f"{escape(_truncate(text))}{tail}"
        )

    title = f"[{meta.color}]●[/] [b]{index}. {meta.label}[/b]"
    return Panel(
        "\n".join(lines), title=title, title_align="left", border_style=meta.color
    )


def _default_console() -> Console:
    """A Console that won't crash on a legacy Windows (cp1252) terminal.

    The report uses box-drawing and marker glyphs (●, ▶, ✓); on a non-UTF-8
    console rich raises UnicodeEncodeError mid-render. Switch stdout to UTF-8
    (replacing anything truly unencodable) so the report renders everywhere.
    No-op where stdout is already UTF-8 or can't be reconfigured.
    """
    try:
        enc = (sys.stdout.encoding or "").lower()
        if enc.replace("-", "") != "utf8":
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    return Console()


def print_report(
    results: list[Result], summary: dict, console: Console | None = None
) -> None:
    """Print the headline summary and one panel per question."""
    console = console or _default_console()

    subtitle = (
        f"total {summary['total']} · failures {summary['failures']} "
        f"(retrieval {summary['retrieval_side']}, generation {summary['generation_side']})"
        f" · errors {summary['errors']}"
    )
    console.print(
        Panel(
            f"[bold]{escape(summary['headline'])}[/bold]\n[dim]{subtitle}[/dim]",
            title="ragdx diagnosis",
            border_style="cyan",
        )
    )
    for index, r in enumerate(results, start=1):
        console.print(_result_panel(index, r))


# --------------------------------------------------------------------------
# Exporters
# --------------------------------------------------------------------------


def _result_dict(r: Result) -> dict:
    meta = VERDICT_META[r.verdict]
    reachable = r.judgment.reachable_chunk
    return {
        "id": r.trace.id,
        "question": r.trace.question,
        "expected_answer": r.trace.expected_answer,
        "generated_answer": r.trace.generated_answer,
        "verdict": r.verdict.value,
        "label": meta.label,
        "stage": meta.stage,
        "fault_stage": fault_stage(r.verdict),
        "lead": meta.lead,
        "fix": meta.fix,
        "judgment": r.judgment.model_dump(),
        "chunks": [
            {
                "n": i,
                "score": score,
                "holds_answer": reachable == i,
                "text": text,
            }
            for i, (text, score) in enumerate(chunk_items(r), start=1)
        ],
    }


def to_json(results: list[Result], summary: dict) -> str:
    """Serialize the full report as indented JSON."""
    payload = {"summary": summary, "results": [_result_dict(r) for r in results]}
    return json.dumps(payload, indent=2, ensure_ascii=False)


def to_markdown(results: list[Result], summary: dict) -> str:
    """Render the report as Markdown."""
    out: list[str] = ["# ragdx diagnosis", "", f"> {summary['headline']}", ""]
    out.append(
        f"**Total:** {summary['total']} — **Failures:** {summary['failures']} "
        f"(retrieval {summary['retrieval_side']}, generation {summary['generation_side']}), "
        f"**Errors:** {summary['errors']}"
    )
    out.append("")

    for index, r in enumerate(results, start=1):
        meta = VERDICT_META[r.verdict]
        t = r.trace
        fault = fault_stage(r.verdict)
        stage_line = (
            f"retrieval → generation (fault: **{fault}**)"
            if fault
            else "retrieval → generation"
        )
        out += [
            f"## {index}. {meta.label} — `{r.verdict.value}`",
            "",
            f"**Q:** {t.question}",
            "",
            f"- **Pipeline:** {stage_line}",
            f"- **Why:** {meta.lead}",
            f"- **Fix:** {meta.fix}",
            f"- **Generated:** {t.generated_answer or '(empty)'}",
            f"- **Expected:** {t.expected_answer}",
        ]
        if r.judgment.rationale:
            out.append(f"- **Judge:** {r.judgment.rationale}")

        items = chunk_items(r)
        if items:
            out += ["", "**Chunks:**", ""]
            reachable = r.judgment.reachable_chunk
            for i, (text, score) in enumerate(items, start=1):
                score_str = f"{score:.2f}" if score is not None else "—"
                mark = "  ← holds the answer" if reachable == i else ""
                out.append(f"{i}. `{score_str}` {_truncate(text)}{mark}")
        out.append("")

    return "\n".join(out)
