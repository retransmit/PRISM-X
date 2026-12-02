"""Versioned migrations for the audit log: a fresh database reaches the head revision,
a log written by the current service is adopted with every row kept, and several
processes may migrate at once."""

from __future__ import annotations

import threading

import pytest
from sqlalchemy import create_engine, inspect, text

from prism.api import migrate

COMPLETION_COLUMNS = {"completion", "attempts", "claimed_until", "completed_at", "completion_error", "model_fingerprint"}


def _columns(url: str, table: str) -> set[str]:
    engine = create_engine(url)
    try:
        return {column["name"] for column in inspect(engine).get_columns(table)}
    finally:
        engine.dispose()


def _scalar(url: str, sql: str):
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            return conn.execute(text(sql)).scalar()
    finally:
        engine.dispose()


def _execute(url: str, *statements: str) -> None:
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            for statement in statements:
                conn.execute(text(statement))
    finally:
        engine.dispose()


def test_a_fresh_database_reaches_head(audit_url):
    assert migrate.upgrade(audit_url) == migrate.HEAD == "0004"

    engine = create_engine(audit_url)
    try:
        inspector = inspect(engine)
        assert {"transaction_log", "decision", "label", "alembic_version"} <= set(inspector.get_table_names())
        unique = [
            index for index in inspector.get_indexes("transaction_log")
            if index["unique"] and index["column_names"] == ["transaction_id"]
        ]
        constraints = [
            c for c in inspector.get_unique_constraints("transaction_log") if c["column_names"] == ["transaction_id"]
        ]
        assert unique or constraints, "transaction ids must be unique"
    finally:
        engine.dispose()
    assert COMPLETION_COLUMNS <= _columns(audit_url, "transaction_log")


def test_a_verdict_records_its_subject(audit_url):
    migrate.upgrade(audit_url)
    assert "actor_subject" in _columns(audit_url, "decision")


def test_upgrade_twice_changes_nothing(audit_url):
    migrate.upgrade(audit_url)
    _execute(audit_url, _row_sql("txn-1"))

    assert migrate.upgrade(audit_url) == "0004"
    assert _scalar(audit_url, "SELECT COUNT(*) FROM transaction_log") == 1
    assert _scalar(audit_url, "SELECT COUNT(*) FROM alembic_version") == 1


def _row_sql(transaction_id: str) -> str:
    return (
        "INSERT INTO transaction_log (transaction_id, received_at, amount, time_feature, primary_model,"
        " risk_score, flagged, latency_ms, scores_json)"
        f" VALUES ('{transaction_id}', '2026-11-30 06:00:00+00:00', 12.5, 100.0, 'xgboost', 0.9, TRUE, 20.0, '[]')"
    )


def test_a_log_written_by_todays_code_is_adopted(audit_url):
    # Today's service creates the 0001 schema with no revision recorded.
    migrate.upgrade(audit_url, target="0001")
    _execute(
        audit_url,
        "DROP TABLE alembic_version",
        _row_sql("txn-1"), _row_sql("txn-2"), _row_sql("txn-3"),
        "INSERT INTO decision (transaction_id, actor, verdict, note, decided_at)"
        " VALUES ('txn-1', 'analyst', 'fraud', NULL, '2026-11-30 06:01:00+00:00')",
        "INSERT INTO label (transaction_id, label, source, known_at, recorded_at)"
        " VALUES ('txn-1', 1, 'analyst', 100.0, '2026-11-30 06:01:00+00:00')",
    )

    assert migrate.upgrade(audit_url) == "0004"

    assert _scalar(audit_url, "SELECT COUNT(*) FROM transaction_log") == 3
    assert _scalar(audit_url, "SELECT COUNT(*) FROM decision") == 1
    assert _scalar(audit_url, "SELECT COUNT(*) FROM label") == 1
    assert _scalar(audit_url, "SELECT COUNT(*) FROM transaction_log WHERE completion = 'done'") == 3
    assert _scalar(audit_url, "SELECT version_num FROM alembic_version") == "0004"


def test_a_log_from_before_the_context_columns_is_adopted(tmp_path):
    from tests.test_audit_db import _old_log

    path = tmp_path / "old.db"
    _old_log(path)
    url = f"sqlite:///{path.as_posix()}"

    assert migrate.upgrade(url) == "0004"

    assert _scalar(url, "SELECT transaction_id FROM transaction_log") == "txn-old"
    assert _scalar(url, "SELECT completion FROM transaction_log") == "done"
    assert {"card_id", "request_json", "bundle_id"} | COMPLETION_COLUMNS <= _columns(url, "transaction_log")
    assert "decision" in inspect(create_engine(url)).get_table_names()


def test_two_processes_migrating_at_once_both_succeed(postgres_url):
    results: list[str] = []
    errors: list[BaseException] = []

    def run() -> None:
        try:
            results.append(migrate.upgrade(postgres_url))
        except BaseException as exc:  # noqa: BLE001  reported by the assertion below
            errors.append(exc)

    threads = [threading.Thread(target=run) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors, errors
    assert results == ["0004", "0004"]
    assert _scalar(postgres_url, "SELECT COUNT(*) FROM alembic_version") == 1


@pytest.mark.parametrize("bad", ["0005", "nonsense"])
def test_an_unknown_target_is_refused(tmp_path, bad):
    with pytest.raises(Exception):
        migrate.upgrade(f"sqlite:///{(tmp_path / 'x.db').as_posix()}", target=bad)
