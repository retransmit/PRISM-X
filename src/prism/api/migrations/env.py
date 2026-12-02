"""Alembic's environment for the audit log.

Migrations run only through ``prism.api.migrate.upgrade``, which hands over an open
connection; there is no alembic.ini and no logging configuration here.
"""

from __future__ import annotations

from alembic import context

connection = context.config.attributes["connection"]
context.configure(connection=connection, render_as_batch=connection.dialect.name == "sqlite")
with context.begin_transaction():
    context.run_migrations()
