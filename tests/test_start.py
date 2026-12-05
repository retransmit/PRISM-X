"""The one-click launcher (start.py): which track it starts, the demo configuration it writes,
and the files that make it one click on each platform."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("prism_start", ROOT / "start.py")
start = importlib.util.module_from_spec(spec)
spec.loader.exec_module(start)


def _track(root: Path, track: str, data: bool = True) -> None:
    (root / "models" / track).mkdir(parents=True)
    (root / "models" / track / "manifest.json").write_text("{}", encoding="utf-8")
    if data:
        csv = root / "data" / "raw" / ("india/demo_in.csv" if track == "india" else "creditcard.csv")
        csv.parent.mkdir(parents=True, exist_ok=True)
        csv.write_text("x\n", encoding="utf-8")


def test_auto_prefers_the_indian_track_when_both_are_ready(tmp_path):
    _track(tmp_path, "india")
    _track(tmp_path, "ulb")
    assert start.choose_track(tmp_path, "auto") == "india"


def test_auto_falls_back_to_ulb_and_ignores_a_track_without_its_replay_data(tmp_path):
    _track(tmp_path, "india", data=False)
    _track(tmp_path, "ulb")
    assert start.choose_track(tmp_path, "auto") == "ulb"


def test_no_trained_track_is_refused_with_the_command_to_train(tmp_path):
    with pytest.raises(start.StartError, match="prism.training.train"):
        start.choose_track(tmp_path, "auto")
    with pytest.raises(start.StartError, match="--track ulb"):
        start.choose_track(tmp_path, "ulb")


def test_tokens_cover_every_role_and_survive_a_restart(tmp_path):
    first = start.demo_tokens(tmp_path)
    assert set(first) == set(start.ROLES)
    assert len(set(first.values())) == len(start.ROLES)
    assert all(len(token) >= 40 for token in first.values())
    assert start.demo_tokens(tmp_path) == first


def test_the_overlay_turns_the_demo_on_with_its_own_log_and_every_token(tmp_path):
    tokens = start.demo_tokens(tmp_path)
    overlay = yaml.safe_load(start.write_overlay(tmp_path, "india", tokens).read_text(encoding="utf-8"))
    assert overlay["track"] == "india"
    assert overlay["api"]["demo_login"] is True
    assert overlay["api"]["credentials"] == tokens
    assert overlay["api"]["database_url"].startswith("sqlite:///")
    assert overlay["api"]["database_url"].endswith("/audit_india.db")


def test_each_run_starts_with_an_empty_audit_log_and_keeps_the_last_one(tmp_path):
    """The replay resends the export's ids from the start; a kept log would answer them from the log
    and the feed would not move."""
    (tmp_path / "audit_india.db").write_text("run 1", encoding="utf-8")
    (tmp_path / "audit_india.db-wal").write_text("wal 1", encoding="utf-8")
    start.fresh_audit_log(tmp_path, "india")
    assert not (tmp_path / "audit_india.db").exists() and not (tmp_path / "audit_india.db-wal").exists()
    assert (tmp_path / "audit_india.prev.db").read_text(encoding="utf-8") == "run 1"
    (tmp_path / "audit_india.db").write_text("run 2", encoding="utf-8")
    start.fresh_audit_log(tmp_path, "india")
    assert (tmp_path / "audit_india.prev.db").read_text(encoding="utf-8") == "run 2"
    assert not (tmp_path / "audit_india.prev.db-wal").exists()
    start.fresh_audit_log(tmp_path, "ulb")  # nothing there: no error


def test_the_environment_interpreter_is_where_each_platform_puts_it(tmp_path, monkeypatch):
    monkeypatch.setattr(start, "WINDOWS", True)
    assert start.venv_python(tmp_path) == tmp_path / ".venv" / "Scripts" / "python.exe"
    monkeypatch.setattr(start, "WINDOWS", False)
    assert start.venv_python(tmp_path) == tmp_path / ".venv" / "bin" / "python"


def test_each_platform_has_a_launcher_with_the_line_endings_it_needs():
    assert b"\r\n" in (ROOT / "start.bat").read_bytes()
    for name in ("start.sh", "start.command"):
        data = (ROOT / name).read_bytes()
        assert data.startswith(b"#!") and b"\r\n" not in data
    assert ".prism-demo/" in (ROOT / ".gitignore").read_text(encoding="utf-8")
