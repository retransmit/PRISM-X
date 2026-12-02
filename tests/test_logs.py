"""Logs as one JSON object per line, so a bank's log pipeline can read them."""

from __future__ import annotations

import json
import logging

from prism import config, logs


def test_a_record_is_one_json_object_per_line():
    record = logging.LogRecord("prism.api", logging.WARNING, __file__, 1, 'line one\nline "two"', None, None)
    line = logs.JsonFormatter().format(record)
    assert "\n" not in line
    parsed = json.loads(line)
    assert parsed["message"] == 'line one\nline "two"'
    assert parsed["level"] == "WARNING" and parsed["logger"] == "prism.api"
    assert parsed["time"].endswith("+00:00")


def test_setup_uses_json_when_configured(monkeypatch, capsys):
    monkeypatch.setitem(config.load_config()["logging"], "json", True)
    logs.setup()
    logging.getLogger("prism.test").info("bundle swapped", extra={"bundle_id": "b1"})
    line = capsys.readouterr().out.strip().splitlines()[-1]
    parsed = json.loads(line)
    assert parsed["message"] == "bundle swapped" and parsed["bundle_id"] == "b1"


def test_setup_reads_plainly_when_json_is_off(monkeypatch, capsys):
    monkeypatch.setitem(config.load_config()["logging"], "json", False)
    logs.setup()
    logging.getLogger("prism.test").info("plain words")
    out = capsys.readouterr().out.strip().splitlines()[-1]
    assert "plain words" in out and not out.startswith("{")


def test_setup_keeps_other_handlers_and_installs_its_own_once():
    root = logging.getLogger()
    theirs = logging.NullHandler()
    root.addHandler(theirs)
    try:
        logs.setup()
        logs.setup()
        assert theirs in root.handlers
        assert sum(1 for h in root.handlers if getattr(h, logs.HANDLER_TAG, False)) == 1
    finally:
        root.removeHandler(theirs)


def test_records_reach_the_current_stdout_after_it_changes(capsys):
    logs.setup()
    capsys.readouterr()
    logging.getLogger("prism.test").warning("after the swap")
    assert "after the swap" in capsys.readouterr().out


def test_uvicorn_logs_as_json_too(monkeypatch):
    monkeypatch.setitem(config.load_config()["logging"], "json", True)
    settings = logs.uvicorn_log_config()
    assert all(f.get("()") == "prism.logs.JsonFormatter" for f in settings["formatters"].values())
