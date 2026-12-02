"""Bring an audit log to the current schema.

    prism-migrate [--database-url URL]

A fresh database is created at the head revision. A log written by the service before
migrations existed (tables present, no ``alembic_version``) is first upgraded in place
the way the service always did it, then recorded as the baseline and migrated on, so
no row is lost. On Postgres the whole run holds an advisory lock, so several service
processes starting together migrate once and the others wait.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
import sqlalchemy as sa
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Connection, Engine

from prism import config

MIGRATIONS = Path(__file__).with_name("migrations")
BASELINE = "0001"
HEAD = "0004"


def _alembic(connection: Connection) -> Config:
    cfg = Config()
    cfg.set_main_option("script_location", MIGRATIONS.as_posix())
    cfg.attributes["connection"] = connection
    return cfg


def _create_missing_baseline_tables(engine: Engine, present: set[str]) -> None:
    """The decision and label tables exactly as revision 0001 defines them, for a legacy
    log that predates them; the current models would add later revisions' columns and
    collide with those revisions."""
    metadata = sa.MetaData()
    tables = [
        sa.Table(
            "decision", metadata,
            sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
            sa.Column("transaction_id", sa.String(64), nullable=False, index=True),
            sa.Column("actor", sa.String(16), nullable=False),
            sa.Column("verdict", sa.String(16), nullable=False),
            sa.Column("note", sa.Text, nullable=True),
            sa.Column("decided_at", sa.DateTime(timezone=True), nullable=False),
        ),
        sa.Table(
            "label", metadata,
            sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
            sa.Column("transaction_id", sa.String(64), nullable=False, index=True),
            sa.Column("label", sa.Integer, nullable=False),
            sa.Column("source", sa.String(24), nullable=False),
            sa.Column("known_at", sa.Float, nullable=False, index=True),
            sa.Column("recorded_at", sa.DateTime(timezone=True), nullable=False),
        ),
    ]
    metadata.create_all(engine, tables=[table for table in tables if table.name not in present])


def _adopt_legacy(engine: Engine) -> None:
    """Upgrade a pre-migration log in place and record it as the baseline."""
    from prism.api import db

    names = set(inspect(engine).get_table_names())
    if "transaction_log" not in names or "alembic_version" in names:
        return
    # The legacy upgrade, exactly as init_db ran it: missing tables (create_all never
    # alters an existing one), missing columns, then the unique ids (which refuses a log
    # holding duplicates).
    _create_missing_baseline_tables(engine, names)
    db._ensure_columns(engine)
    db._ensure_unique_ids(engine)
    with engine.begin() as connection:
        command.stamp(_alembic(connection), BASELINE)


def upgrade(url: str | None = None, target: str = "head") -> str:
    """Migrate the audit log at ``url`` (default ``api.database_url``) to ``target``;
    return the revision it is at afterwards."""
    from prism.api import db

    resolved = db.resolve_database_url(url or config.get("api.database_url"))
    engine = create_engine(resolved, future=True)
    postgres = engine.dialect.name == "postgresql"
    lock_key = int(config.get("api.migration_lock_key"))
    try:
        with engine.connect() as holder:
            if postgres:
                holder.execute(text("SELECT pg_advisory_lock(:key)"), {"key": lock_key})
                holder.commit()
            try:
                _adopt_legacy(engine)
                with engine.begin() as connection:
                    command.upgrade(_alembic(connection), target)
                with engine.connect() as connection:
                    revision = MigrationContext.configure(connection).get_current_revision()
            finally:
                if postgres:
                    holder.execute(text("SELECT pg_advisory_unlock(:key)"), {"key": lock_key})
                    holder.commit()
    finally:
        engine.dispose()
    return str(revision)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Bring the audit log to the current schema.")
    parser.add_argument("--database-url", default=None, help="the audit log (default: api.database_url)")
    args = parser.parse_args(argv)
    print(f"[migrate] audit log at revision {upgrade(args.database_url)}")


if __name__ == "__main__":
    main()
