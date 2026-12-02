"""Two settings a process may receive from its environment, so a server
started for a measurement or a deployment needs no file of its own."""

from __future__ import annotations

from prism import config, tracks


def test_the_environment_overrides_the_track_and_the_database_url(monkeypatch):
    monkeypatch.setenv("PRISM_TRACK", "india")
    monkeypatch.setenv("PRISM_DATABASE_URL", "sqlite:///from-the-environment.db")
    assert config.get("track") == "india"
    assert config.get("api.database_url") == "sqlite:///from-the-environment.db"
    tracks.set_active(None)
    assert tracks.active().name == "india"


def test_an_empty_variable_does_not_override(monkeypatch):
    monkeypatch.setenv("PRISM_DATABASE_URL", "")
    assert config.get("api.database_url") == config.load_config()["api"]["database_url"]



def test_the_suite_never_inherits_the_environment_overrides():
    """A developer who exported PRISM_DATABASE_URL to run the service must
    not have the tests write into that log; conftest clears both variables."""
    import os

    assert "PRISM_DATABASE_URL" not in os.environ and "PRISM_TRACK" not in os.environ


def test_a_flag_from_the_environment_reads_zero_as_false(monkeypatch):
    monkeypatch.setenv("PRISM_WORKER_EMBEDDED", "0")
    assert config.flag("worker.embedded") is False
    for truthy in ("1", "true", "YES"):
        monkeypatch.setenv("PRISM_WORKER_EMBEDDED", truthy)
        assert config.flag("worker.embedded") is True


def test_a_flag_without_the_variable_reads_the_setting(monkeypatch):
    monkeypatch.delenv("PRISM_WORKER_EMBEDDED", raising=False)
    monkeypatch.setitem(config.load_config()["worker"], "embedded", False)
    assert config.flag("worker.embedded") is False


def test_an_overlay_named_by_the_environment_replaces_config_local(tmp_path, monkeypatch):
    overlay = tmp_path / "overlay.yaml"
    overlay.write_text("track: india\napi:\n  stats_window: 7\n", encoding="utf-8")
    monkeypatch.setenv("PRISM_LOCAL_CONFIG", str(overlay))

    settings = config.load_config.__wrapped__()
    assert settings["track"] == "india"
    assert settings["api"]["stats_window"] == 7
    # config.local.yaml is not read at all: the committed default stands.
    assert settings["api"]["demo_login"] is False


def test_a_double_underscore_variable_sets_a_nested_key():
    overlay = config.environment_overlay({"PRISM__API__STATS_WINDOW": "7", "PRISM_TRACK": "india", "OTHER": "x"})
    assert overlay == {"api": {"stats_window": 7}}


def test_values_are_read_as_yaml():
    overlay = config.environment_overlay({
        "PRISM__API__DEMO_LOGIN": "false",
        "PRISM__AUTH__OIDC__ALGORITHMS": "[RS256, ES256]",
        "PRISM__AUTH__OIDC__ISSUER": "https://idp.bank.test/realms/x",
    })
    assert overlay["api"]["demo_login"] is False
    assert overlay["auth"]["oidc"]["algorithms"] == ["RS256", "ES256"]
    assert overlay["auth"]["oidc"]["issuer"] == "https://idp.bank.test/realms/x"


def test_a_file_variable_reads_a_secret_without_its_newline(tmp_path):
    secret = tmp_path / "scorer.txt"
    secret.write_text("s3cr3t-token\n", encoding="utf-8")
    overlay = config.environment_overlay({"PRISM__API__CREDENTIALS__SCORER_FILE": str(secret)})
    assert overlay == {"api": {"credentials": {"scorer": "s3cr3t-token"}}}


def test_a_secret_file_is_text_even_when_it_looks_like_a_number(tmp_path):
    secret = tmp_path / "pin.txt"
    secret.write_text("012345\n", encoding="utf-8")
    overlay = config.environment_overlay({"PRISM__API__CREDENTIALS__VIEWER_FILE": str(secret)})
    assert overlay["api"]["credentials"]["viewer"] == "012345"


def test_the_file_wins_over_the_plain_variable(tmp_path):
    secret = tmp_path / "url.txt"
    secret.write_text("postgresql://from-file\n", encoding="utf-8")
    overlay = config.environment_overlay({
        "PRISM__API__DATABASE_URL": "sqlite:///plain.db",
        "PRISM__API__DATABASE_URL_FILE": str(secret),
    })
    assert overlay["api"]["database_url"] == "postgresql://from-file"


def test_the_environment_wins_over_the_overlay(tmp_path, monkeypatch):
    overlay = tmp_path / "overlay.yaml"
    overlay.write_text("api:\n  stats_window: 7\n  port: 9000\n", encoding="utf-8")
    monkeypatch.setenv("PRISM_LOCAL_CONFIG", str(overlay))
    monkeypatch.setenv("PRISM__API__STATS_WINDOW", "11")
    settings = config.load_config.__wrapped__()
    assert settings["api"]["stats_window"] == 11
    assert settings["api"]["port"] == 9000


def test_a_value_yaml_cannot_read_is_kept_as_text():
    overlay = config.environment_overlay({"PRISM__API__FORWARDED_ALLOW_IPS": "*", "PRISM__API__X": "a: b: c"})
    assert overlay["api"]["forwarded_allow_ips"] == "*"
    assert overlay["api"]["x"] == "a: b: c"
