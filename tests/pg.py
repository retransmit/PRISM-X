"""Fixtures that run a storage test on SQLite and, when a server is given, on Postgres.

``PRISM_TEST_POSTGRES_URL`` names a Postgres server where the tests may create and
drop databases (for example ``postgresql://postgres:postgres@127.0.0.1:5432/postgres``).
Without it the Postgres variants skip, so the suite still runs on a machine with no
database server.
"""

from __future__ import annotations

import os
import secrets

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

POSTGRES_VARIABLE = "PRISM_TEST_POSTGRES_URL"


def _psycopg(url: str) -> str:
    """The URL with the psycopg 3 driver named, whatever the variable spelled."""
    parsed = make_url(url)
    return parsed.set(drivername="postgresql+psycopg").render_as_string(hide_password=False)


@pytest.fixture(scope="session")
def pg_admin_url() -> str:
    url = os.environ.get(POSTGRES_VARIABLE, "").strip()
    if not url:
        pytest.skip(f"{POSTGRES_VARIABLE} is not set; the Postgres variant needs a server")
    return _psycopg(url)


def _fresh_postgres_database(admin_url: str):
    name = f"prism_test_{secrets.token_hex(4)}"
    admin = create_engine(admin_url, isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text(f'CREATE DATABASE "{name}"'))
    try:
        yield make_url(admin_url).set(database=name).render_as_string(hide_password=False)
    finally:
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        admin.dispose()


@pytest.fixture
def postgres_url(pg_admin_url):
    """A new, empty Postgres database for one test, dropped afterwards."""
    yield from _fresh_postgres_database(pg_admin_url)


@pytest.fixture(params=["sqlite", "postgres"])
def audit_url(request, tmp_path):
    """An empty audit-log database: a SQLite file, then a Postgres database."""
    if request.param == "sqlite":
        yield f"sqlite:///{(tmp_path / 'audit.db').as_posix()}"
        return
    yield request.getfixturevalue("postgres_url")
