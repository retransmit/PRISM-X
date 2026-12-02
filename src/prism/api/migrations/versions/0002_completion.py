"""The post-answer work as a queue on the row: a completion state, attempts and a lease.

Rows logged before this revision were completed in process or never will be; they
become ``done`` so no worker picks up a row whose request it cannot rebuild.

Revision ID: 0002
Revises: 0001
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("transaction_log") as batch:
        batch.add_column(sa.Column("completion", sa.String(8), nullable=False, server_default="done"))
        batch.add_column(sa.Column("attempts", sa.Integer, nullable=False, server_default="0"))
        batch.add_column(sa.Column("claimed_until", sa.DateTime(timezone=True), nullable=True))
        batch.add_column(sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True))
        batch.add_column(sa.Column("completion_error", sa.Text, nullable=True))
    op.create_index("ix_transaction_log_pending", "transaction_log", ["completion", "id"])


def downgrade() -> None:
    op.drop_index("ix_transaction_log_pending", table_name="transaction_log")
    with op.batch_alter_table("transaction_log") as batch:
        for name in ("completion_error", "completed_at", "claimed_until", "attempts", "completion"):
            batch.drop_column(name)
