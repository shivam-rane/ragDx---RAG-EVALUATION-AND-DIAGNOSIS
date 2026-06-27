"""CLI smoke tests via Typer's runner. Network calls are monkeypatched."""

from __future__ import annotations

import json

from typer.testing import CliRunner

from ragdx.cli import app
from ragdx.llm import LLMError
from ragdx.models import Judgment, Result, Trace, Verdict

runner = CliRunner()


def _result(trace: Trace, verdict: Verdict) -> Result:
    return Result(
        trace=trace,
        judgment=Judgment(reachable=False, faithful=False, correct=False, complete=False),
        verdict=verdict,
    )


def test_version():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "ragdx" in result.stdout


def _fake_run(verdict: Verdict):
    """A run_trace_dicts stub returning one result with the given verdict."""

    def _run(raw):
        return [_result(Trace.from_raw(raw[0]), verdict)]

    return _run


def test_eval_exits_nonzero_on_failure(tmp_path, monkeypatch):
    path = tmp_path / "traces.json"
    path.write_text(
        json.dumps(
            [{"question": "q", "expected_answer": "e", "chunks": ["c"], "generated_answer": "g"}]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("ragdx.cli.run_trace_dicts", _fake_run(Verdict.RETRIEVAL_MISS))
    result = runner.invoke(app, ["eval", str(path)])
    assert result.exit_code == 1  # a failure verdict -> nonzero for CI
    assert "Retrieval miss" in result.stdout


def test_eval_exit_zero_when_all_healthy(tmp_path, monkeypatch):
    path = tmp_path / "traces.json"
    path.write_text(
        json.dumps(
            [{"question": "q", "expected_answer": "e", "chunks": ["c"], "generated_answer": "g"}]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("ragdx.cli.run_trace_dicts", _fake_run(Verdict.HEALTHY))
    result = runner.invoke(app, ["eval", str(path)])
    assert result.exit_code == 0


def test_eval_missing_file_is_friendly():
    result = runner.invoke(app, ["eval", "does_not_exist.json"])
    assert result.exit_code == 2
    assert "File not found" in result.stdout


def test_eval_writes_exports(tmp_path, monkeypatch):
    path = tmp_path / "traces.json"
    path.write_text(
        json.dumps([{"question": "q", "expected_answer": "e", "generated_answer": "g"}]),
        encoding="utf-8",
    )
    monkeypatch.setattr("ragdx.cli.run_trace_dicts", _fake_run(Verdict.HEALTHY))
    md = tmp_path / "report.md"
    js = tmp_path / "report.json"
    result = runner.invoke(app, ["eval", str(path), "--out", str(md), "--json", str(js)])
    assert result.exit_code == 0
    assert md.is_file() and "ragdx diagnosis" in md.read_text(encoding="utf-8")
    assert json.loads(js.read_text(encoding="utf-8"))["summary"]["total"] == 1


def test_check_ok(monkeypatch):
    monkeypatch.setattr("ragdx.cli.chat", lambda prompt, settings=None: "ok")
    result = runner.invoke(app, ["check"])
    assert result.exit_code == 0
    assert "OK" in result.stdout


def test_check_reports_error(monkeypatch):
    def boom(prompt, settings=None):
        raise LLMError("Could not reach the LLM endpoint")

    monkeypatch.setattr("ragdx.cli.chat", boom)
    result = runner.invoke(app, ["check"])
    assert result.exit_code == 1
    assert "FAILED" in result.stdout


def test_demo_requires_both_or_neither_path(tmp_path):
    result = runner.invoke(app, ["demo", "--kb", str(tmp_path / "kb.txt")])
    assert result.exit_code == 2
    assert "both --kb and --cases" in result.stdout
