"""The audit_url fixture: every storage test can run on SQLite and on Postgres."""

from __future__ import annotations

from sqlalchemy import create_engine, inspect, text


def test_the_audit_url_opens_a_working_empty_database(audit_url):
    engine = create_engine(audit_url)
    try:
        with engine.connect() as conn:
            assert conn.execute(text("SELECT 1")).scalar() == 1
            assert inspect(conn).get_table_names() == []
    finally:
        engine.dispose()
