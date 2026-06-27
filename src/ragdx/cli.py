"""Command-line interface for ragdx: `eval`, `capture`, `run`, `demo`, `check`."""

from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel

from ragdx import __version__
from ragdx.config import Settings
from ragdx.llm import LLMError, chat
from ragdx.models import Trace
from ragdx.pipeline import run_live, run_trace_dicts, summarize
from ragdx.report import print_report, to_json, to_markdown

# When stdout is redirected (a pipe or CI), Python uses the locale codec — on
# Windows that's cp1252, which can't encode the report's box/marker glyphs.
# Force UTF-8 (replacing anything unencodable) so output never crashes.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):  # not a reconfigurable TextIO
        pass

app = typer.Typer(
    add_completion=False,
    help="Diagnose WHY each RAG answer failed — localize each failure to retrieval or generation.",
)
console = Console()

ENV_HINT = (
    "Check RAGDX_BASE_URL / RAGDX_API_KEY / RAGDX_MODEL (see .env.example), "
    "then verify with `ragdx check`."
)

# Demo data derived from data/sample_traces.json (kept in sync); used by
# `ragdx demo` when no --kb/--cases are supplied, so demo needs no local files.
_SAMPLE_TRACES = [
    {
        "question": "What is the capital of France?",
        "expected_answer": "Paris",
        "chunks": [
            "France is a country in Western Europe. Its capital and largest city is Paris.",
            "The Seine river flows through the centre of Paris.",
        ],
    },
    {
        "question": "Who wrote the novel 'Beloved'?",
        "expected_answer": "Toni Morrison",
        "chunks": [
            "Beloved is a 1987 novel by the American author Toni Morrison.",
            "Moby-Dick is an 1851 novel by Herman Melville.",
        ],
    },
    {
        "question": "When did Apollo 11 land on the Moon?",
        "expected_answer": "July 20, 1969",
        "chunks": [
            "Apollo 11 was the first crewed Moon landing. The lunar module Eagle landed on July 20, 1969.",
        ],
    },
    {
        "question": "Name the three additive primary colors.",
        "expected_answer": "Red, green, and blue.",
        "chunks": [
            "In additive color mixing, the three primary colors are red, green, and blue.",
        ],
    },
]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _fail(message: str, code: int = 2) -> None:
    console.print(f"[red]{message}[/red]")
    raise typer.Exit(code)


def _load_json_array(path: Path) -> list:
    if not path.is_file():
        _fail(f"File not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        _fail(f"{path}: invalid JSON ({exc})")
    if not isinstance(data, list):
        _fail(f"{path}: expected a JSON array, got {type(data).__name__}")
    return data


def _load_cases(path: Path) -> list[tuple[str, str]]:
    """Load (question, expected) pairs from a JSON array of pairs or objects."""
    cases: list[tuple[str, str]] = []
    for item in _load_json_array(path):
        if isinstance(item, (list, tuple)) and len(item) == 2:
            cases.append((str(item[0]), str(item[1])))
        elif isinstance(item, dict):
            t = Trace.from_raw({**item, "generated_answer": item.get("generated_answer", "")})
            cases.append((t.question, t.expected_answer))
        else:
            _fail(f"{path}: each case must be [question, expected] or an object")
    return cases


def _demo_data() -> tuple[str, list[tuple[str, str]]]:
    seen: set[str] = set()
    kb_chunks: list[str] = []
    for t in _SAMPLE_TRACES:
        for chunk in t["chunks"]:
            if chunk not in seen:
                seen.add(chunk)
                kb_chunks.append(chunk)
    kb = "\n\n".join(kb_chunks)
    cases = [(t["question"], t["expected_answer"]) for t in _SAMPLE_TRACES]
    return kb, cases


def _maybe_export(results, summary, out: Optional[Path], json_out: Optional[Path]) -> None:
    if out is not None:
        out.write_text(to_markdown(results, summary), encoding="utf-8")
        console.print(f"Wrote Markdown report to [bold]{out}[/bold]")
    if json_out is not None:
        json_out.write_text(to_json(results, summary), encoding="utf-8")
        console.print(f"Wrote JSON report to [bold]{json_out}[/bold]")


def _note_errors(summary: dict) -> None:
    if summary["errors"]:
        console.print(
            f"[yellow]{summary['errors']} trace(s) errored during diagnosis.[/yellow] "
            f"[dim]{ENV_HINT}[/dim]"
        )


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------


@app.command("eval")
def eval_cmd(
    path: Path = typer.Argument(..., help="JSON array of traces to diagnose."),
    out: Optional[Path] = typer.Option(None, "--out", help="Write a Markdown report here."),
    json_out: Optional[Path] = typer.Option(None, "--json", help="Write a JSON report here."),
) -> None:
    """Diagnose a JSON array of traces. Exits nonzero if any trace fails (for CI)."""
    raw = _load_json_array(path)
    if not raw:
        _fail(f"No traces found in {path}", code=1)

    console.print(f"Diagnosing [bold]{len(raw)}[/bold] trace(s) ...")
    try:
        results = run_trace_dicts(raw)
    except ValueError as exc:
        _fail(f"Invalid trace in {path}: {exc}")
    summary = summarize(results)

    print_report(results, summary)
    _maybe_export(results, summary, out, json_out)
    _note_errors(summary)

    if summary["failures"] or summary["errors"]:
        raise typer.Exit(1)


def _resolve_capture_fns(spec: str):
    """Import a user entrypoint and return (retrieve_fn, generate_fn).

    `spec` is either ``module`` (which must expose ``retrieve_fn``/``generate_fn``
    or ``retrieve``/``generate``) or ``module:factory`` where ``factory()``
    returns the (retrieve_fn, generate_fn) pair. The current directory is added
    to sys.path so a local ``mymodule.py`` works.
    """
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    mod_name, _, attr = spec.partition(":")
    try:
        mod = importlib.import_module(mod_name)
    except Exception as exc:  # noqa: BLE001
        _fail(f"Could not import module {mod_name!r}: {exc}")

    if attr:
        factory = getattr(mod, attr, None)
        if not callable(factory):
            _fail(f"{spec}: {attr!r} is not callable")
        try:
            retrieve_fn, generate_fn = factory()
        except Exception as exc:  # noqa: BLE001
            _fail(f"{spec}: factory call failed: {exc}")
    else:
        retrieve_fn = getattr(mod, "retrieve_fn", None) or getattr(mod, "retrieve", None)
        generate_fn = getattr(mod, "generate_fn", None) or getattr(mod, "generate", None)

    if not callable(retrieve_fn) or not callable(generate_fn):
        _fail(
            f"module {mod_name!r} must define retrieve_fn/generate_fn "
            "(or retrieve/generate), or use module:factory"
        )
    return retrieve_fn, generate_fn


@app.command()
def capture(
    cases: Path = typer.Option(..., "--cases", help="JSON/JSONL of {question, expected_answer}."),
    out: Path = typer.Option(..., "--out", help="Where to write the captured traces JSON."),
    module: str = typer.Option(
        ...,
        "--module",
        help="Entrypoint: 'mymodule' (exposing retrieve_fn/generate_fn) or 'mymodule:factory'.",
    ),
    k: int = typer.Option(5, "-k", "--top-k", min=1, help="Chunks to retrieve per question."),
) -> None:
    """Drive YOUR retrieve/generate functions over cases and write traces JSON."""
    from ragdx.capture import capture_records

    if not cases.is_file():
        _fail(f"File not found: {cases}")
    retrieve_fn, generate_fn = _resolve_capture_fns(module)

    console.print(f"Capturing traces with [cyan]{module}[/cyan] (top-k={k}) ...")
    try:
        records = capture_records(cases, retrieve_fn, generate_fn, k=k)
    except ValueError as exc:
        _fail(f"Invalid cases in {cases}: {exc}")
    out.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(
        f"Wrote [bold]{len(records)}[/bold] trace(s) to [bold]{out}[/bold]. "
        f"Diagnose with: [cyan]ragdx eval {out}[/cyan]"
    )


@app.command("gen-testset")
def gen_testset(
    docs: Path = typer.Option(
        ..., "--docs", help="Document source: a text/markdown file or a directory of them."
    ),
    out: Path = typer.Option(..., "--out", help="Where to write the generated cases JSON."),
    n: int = typer.Option(6, "-n", "--answerable", min=1, help="Answerable questions to generate."),
    unanswerable: int = typer.Option(
        2, "--unanswerable", min=0, help="Unanswerable probe questions (exercise retrieval_miss)."
    ),
    model: Optional[str] = typer.Option(
        None, "--model", help="Override the generation model for this run (a stronger model writes better probes)."
    ),
) -> None:
    """Auto-generate a {question, expected_answer} test set from your documents (LLM reads them)."""
    from ragdx.testgen import generate_test_set

    if not docs.exists():
        _fail(f"Documents path not found: {docs}")
    if model:
        os.environ["RAGDX_MODEL"] = model
        from ragdx.config import get_settings

        get_settings.cache_clear()
    console.print(
        f"Reading [cyan]{docs}[/cyan]; generating {n} answerable + {unanswerable} unanswerable cases ..."
    )
    try:
        cases = generate_test_set(docs, n=n, n_unanswerable=unanswerable)
    except LLMError as exc:
        _fail(f"Generation failed (LLM): {exc}")
    except ValueError as exc:
        _fail(f"Generation failed: {exc}")
    out.write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")
    n_probe = sum(1 for c in cases if c.get("answerable") is False)
    console.print(
        f"Wrote [bold]{len(cases)}[/bold] cases ({n_probe} unanswerable probes) to [bold]{out}[/bold].\n"
        f"Review/edit it, then run it against your RAG: "
        f"[cyan]ragdx run --url <your-rag-url> --cases {out}[/cyan]"
    )


@app.command()
def run(
    cases: Path = typer.Option(..., "--cases", help="JSON/JSONL of {question, expected_answer}."),
    url: Optional[str] = typer.Option(
        None, "--url", help="RAG endpoint URL (POST {question} -> {chunks, answer})."
    ),
    module: Optional[str] = typer.Option(
        None,
        "--module",
        help="Alternatively, a Python entrypoint 'mymod:make_pipeline' (factory) or 'mymod'.",
    ),
    k: int = typer.Option(5, "-k", "--k", "--top-k", min=1, help="Chunks to retrieve per question."),
    out: Optional[Path] = typer.Option(None, "--out", help="Write the JSON report here."),
) -> None:
    """End-to-end: capture from YOUR RAG system (--url or --module), then diagnose."""
    from ragdx.capture import capture_and_diagnose

    if bool(url) == bool(module):
        _fail("Provide exactly one of --url or --module.")
    if not cases.is_file():
        _fail(f"File not found: {cases}")

    if url:
        from ragdx.integrations.http import from_http_endpoint

        retrieve_fn, generate_fn = from_http_endpoint(url)
        source = url
    else:
        retrieve_fn, generate_fn = _resolve_capture_fns(module)
        source = module

    console.print(f"Capturing + diagnosing via [cyan]{source}[/cyan] (top-k={k}) ...")
    try:
        results = capture_and_diagnose(cases, retrieve_fn, generate_fn, k=k)
    except (ValueError, LLMError) as exc:
        _fail(f"Run failed: {exc}")
    summary = summarize(results)
    print_report(results, summary)
    if out is not None:
        out.write_text(to_json(results, summary), encoding="utf-8")
        console.print(f"Wrote JSON report to [bold]{out}[/bold]")
    _note_errors(summary)
    if summary["failures"] or summary["errors"]:
        raise typer.Exit(1)


def _find_benchmark_dir() -> Optional[Path]:
    candidates = [
        Path.cwd() / "benchmark",
        Path(__file__).resolve().parents[2] / "benchmark",  # repo root (editable install)
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


@app.command()
def benchmark(
    n: int = typer.Option(40, "--n", min=1, help="Dataset rows to sample (free-tier friendly)."),
    model: Optional[str] = typer.Option(
        None,
        "--model",
        help="Override just the judge model for this run (base_url/key stay from config). "
        "Handy for A/B-ing models without editing .env.",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Print the full dataset schema and detected field mapping "
        "(default: a one-line load summary, for clean screenshots).",
    ),
) -> None:
    """Validate ragdx verdicts against human-labeled RAG data: fetch -> convert -> score."""
    bench = _find_benchmark_dir()
    if bench is None:
        _fail("benchmark/ directory not found — run from the repo root.")
    sys.path.insert(0, str(bench))
    try:
        import convert
        import fetch_dataset
        import score
    except ImportError as exc:
        _fail(f"Could not import benchmark modules: {exc}")

    if model:
        # Process-local override of only the model; base_url/api_key still resolve
        # from the environment/.env. Touches no files.
        os.environ["RAGDX_MODEL"] = model
        from ragdx.config import get_settings

        get_settings.cache_clear()
        console.print(f"[dim]Judge model override (this run only): {model}[/dim]")

    console.print(f"[bold]ragdx benchmark[/bold] - sampling {n} rows ...")
    try:
        fetch_dataset.run(n=n, out_dir=str(bench), verbose=verbose)
    except SystemExit as exc:  # missing 'datasets' dependency
        _fail(str(exc))
    except Exception as exc:  # noqa: BLE001 - surface schema/error to adjust mapping
        _fail(f"Dataset load failed: {exc}")
    convert.run(out_dir=str(bench))
    score.run(out_dir=str(bench))


@app.command()
def demo(
    kb: Optional[Path] = typer.Option(None, "--kb", help="Knowledge-base text file."),
    cases: Optional[Path] = typer.Option(
        None, "--cases", help="JSON array of [question, expected] cases."
    ),
    k: int = typer.Option(3, "-k", "--top-k", min=1, help="Chunks to retrieve per question."),
) -> None:
    """Run live mode: retrieve, generate, then diagnose. Uses built-in data if no paths."""
    if bool(kb) != bool(cases):
        _fail("Provide both --kb and --cases, or neither (to use the built-in demo).")

    if kb and cases:
        if not kb.is_file():
            _fail(f"File not found: {kb}")
        kb_text = kb.read_text(encoding="utf-8")
        case_list = _load_cases(cases)
    else:
        kb_text, case_list = _demo_data()
        console.print("[dim]Using built-in demo data (no --kb/--cases given).[/dim]")

    console.print(
        f"Running live RAG over [bold]{len(case_list)}[/bold] question(s), top-k={k} ..."
    )
    results = run_live(kb_text, case_list, k)
    summary = summarize(results)

    print_report(results, summary)
    _note_errors(summary)


@app.command()
def check() -> None:
    """Make one tiny call to the configured model and report OK or the exact error."""
    settings = Settings.from_env()
    key_state = "[green]set[/green]" if settings.api_key else "[red]missing[/red]"
    console.print(
        Panel(
            f"base_url : {settings.base_url}\n"
            f"model    : {settings.model}\n"
            f"api_key  : {key_state}\n"
            f"api_style: {settings.api_style}",
            title="ragdx config",
            border_style="cyan",
            title_align="left",
        )
    )
    try:
        reply = chat("Reply with exactly the word: ok", settings)
    except LLMError as exc:
        console.print(f"[red]FAILED[/red]\n{exc}")
        raise typer.Exit(1) from exc
    except Exception as exc:  # noqa: BLE001 - surface anything to the user clearly
        console.print(
            f"[red]FAILED[/red] ({type(exc).__name__}): {exc}\n[dim]{ENV_HINT}[/dim]"
        )
        raise typer.Exit(1) from exc
    console.print(f"[green]OK[/green] — model replied: {reply.strip()[:80]!r}")


@app.command()
def version() -> None:
    """Print the ragdx version."""
    console.print(f"ragdx {__version__}")


if __name__ == "__main__":  # pragma: no cover
    app()
