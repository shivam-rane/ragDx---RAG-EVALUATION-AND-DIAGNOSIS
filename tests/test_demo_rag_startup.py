"""Startup corpus-restore behaviour for demo_rag.

demo_rag's corpus is in-memory, so on boot it restores a corpus backup
(a /corpus snapshot) when one is present and valid, and otherwise falls back
to the built-in DOCS. These tests pin the "safe by construction" contract:
every malformed / missing input yields the default corpus, never an error.
"""

from __future__ import annotations

import json
from pathlib import Path

from demo_rag import app
from demo_rag.corpus import DOCS


def _write(path: Path, payload) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_reads_valid_backup(tmp_path):
    docs = ["alpha policy text", "beta policy text", "gamma policy text"]
    p = _write(tmp_path / "backup.json", {"documents": docs})
    assert app._read_corpus_backup(p) == docs


def test_strips_and_drops_blank_and_non_string_entries(tmp_path):
    p = _write(
        tmp_path / "backup.json",
        {"documents": ["  keep me  ", "", "   ", 42, None, "also kept"]},
    )
    assert app._read_corpus_backup(p) == ["keep me", "also kept"]


def test_missing_file_returns_none(tmp_path):
    assert app._read_corpus_backup(tmp_path / "nope.json") is None


def test_malformed_json_returns_none(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{not valid json", encoding="utf-8")
    assert app._read_corpus_backup(p) is None


def test_wrong_shape_returns_none(tmp_path):
    assert app._read_corpus_backup(_write(tmp_path / "a.json", ["just", "a", "list"])) is None
    assert app._read_corpus_backup(_write(tmp_path / "b.json", {"documents": "a string"})) is None
    assert app._read_corpus_backup(_write(tmp_path / "c.json", {"other": []})) is None


def test_empty_after_cleaning_returns_none(tmp_path):
    assert app._read_corpus_backup(_write(tmp_path / "a.json", {"documents": []})) is None
    assert app._read_corpus_backup(_write(tmp_path / "b.json", {"documents": ["", "  "]})) is None


def test_backup_path_honours_env_override(tmp_path, monkeypatch):
    custom = tmp_path / "custom_backup.json"
    monkeypatch.setenv("DEMO_RAG_CORPUS_BACKUP", str(custom))
    assert app._backup_path() == custom


def test_initial_corpus_uses_backup_when_present(tmp_path, monkeypatch):
    docs = ["restored chunk one about vacation", "restored chunk two about leave"]
    p = _write(tmp_path / "backup.json", {"documents": docs})
    monkeypatch.setenv("DEMO_RAG_CORPUS_BACKUP", str(p))
    restored, retriever = app._initial_corpus()
    assert restored == docs
    assert retriever.retrieve("vacation", k=1)[0]["text"] == docs[0]


def test_initial_corpus_falls_back_to_builtin(tmp_path, monkeypatch):
    monkeypatch.setenv("DEMO_RAG_CORPUS_BACKUP", str(tmp_path / "absent.json"))
    restored, _ = app._initial_corpus()
    assert restored == list(DOCS)


# --------------------------------------------------------------------------
# Save-on-ingest (atomic write) — pairs with load-on-boot.
# --------------------------------------------------------------------------


def test_save_then_read_round_trips(tmp_path, monkeypatch):
    target = tmp_path / "backup.json"
    monkeypatch.setenv("DEMO_RAG_CORPUS_BACKUP", str(target))
    docs = ["chunk with unicode café ☕", "second chunk", "third chunk"]
    app._save_corpus_backup(docs)
    assert app._read_corpus_backup(target) == docs


def test_save_leaves_no_temp_files(tmp_path, monkeypatch):
    target = tmp_path / "backup.json"
    monkeypatch.setenv("DEMO_RAG_CORPUS_BACKUP", str(target))
    app._save_corpus_backup(["only chunk"])
    leftovers = [p.name for p in tmp_path.iterdir() if p.name != "backup.json"]
    assert leftovers == []


def test_save_failure_is_swallowed(tmp_path, monkeypatch, capsys):
    # Point the backup at a path whose parent is a file, so mkdir/replace fail.
    blocker = tmp_path / "afile"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setenv("DEMO_RAG_CORPUS_BACKUP", str(blocker / "backup.json"))
    app._save_corpus_backup(["chunk"])  # must not raise
    assert "failed to save corpus backup" in capsys.readouterr().err


def test_ingest_persists_corpus_for_next_boot(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    target = tmp_path / "backup.json"
    monkeypatch.setenv("DEMO_RAG_CORPUS_BACKUP", str(target))
    client = TestClient(app.app)
    resp = client.post("/ingest", json={"documents": "First para.\n\nSecond para.", "mode": "replace"})
    assert resp.status_code == 200
    saved = app._read_corpus_backup(target)
    assert saved == ["First para.", "Second para."]
    # A fresh boot reading that file restores the same corpus.
    restored, _ = app._initial_corpus()
    assert restored == saved
