"""The audit log as the service wrote it before migrations existed.

Revision ID: 0001
Revises:
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "transaction_log",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("transaction_id", sa.String(64), nullable=False),
        sa.Column("received_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("amount", sa.Float, nullable=False),
        sa.Column("time_feature", sa.Float, nullable=False),
        sa.Column("primary_model", sa.String(32), nullable=False),
        sa.Column("risk_score", sa.Float, nullable=False),
        sa.Column("flagged", sa.Boolean, nullable=False),
        sa.Column("latency_ms", sa.Float, nullable=False),
        sa.Column("scores_json", sa.Text, nullable=False),
        sa.Column("explanation_json", sa.Text, nullable=True),
        sa.Column("card_id", sa.String(64), nullable=True),
        sa.Column("merchant", sa.String(120), nullable=True),
        sa.Column("channel", sa.String(32), nullable=True),
        sa.Column("currency", sa.String(8), nullable=True),
        sa.Column("mcc", sa.String(64), nullable=True),
        sa.Column("channel_type", sa.String(32), nullable=True),
        sa.Column("request_hash", sa.String(64), nullable=True),
        sa.Column("request_json", sa.Text, nullable=True),
        sa.Column("bundle_id", sa.String(40), nullable=True),
    )
    op.create_index("ix_transaction_log_transaction_id", "transaction_log", ["transaction_id"], unique=True)
    op.create_index("ix_transaction_log_received_at", "transaction_log", ["received_at"])
    op.create_index("ix_transaction_log_risk_score", "transaction_log", ["risk_score"])
    op.create_index("ix_transaction_log_flagged", "transaction_log", ["flagged"])
    op.create_index("ix_transaction_log_card_id", "transaction_log", ["card_id"])
    op.create_index("ix_transaction_log_card_id_time", "transaction_log", ["card_id", "time_feature"])

    op.create_table(
        "decision",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("transaction_id", sa.String(64), nullable=False),
        sa.Column("actor", sa.String(16), nullable=False),
        sa.Column("verdict", sa.String(16), nullable=False),
        sa.Column("note", sa.Text, nullable=True),
        sa.Column("decided_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_decision_transaction_id", "decision", ["transaction_id"])

    op.create_table(
        "label",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("transaction_id", sa.String(64), nullable=False),
        sa.Column("label", sa.Integer, nullable=False),
        sa.Column("source", sa.String(24), nullable=False),
        sa.Column("known_at", sa.Float, nullable=False),
        sa.Column("recorded_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_label_transaction_id", "label", ["transaction_id"])
    op.create_index("ix_label_known_at", "label", ["known_at"])


def downgrade() -> None:
    op.drop_table("label")
    op.drop_table("decision")
    op.drop_table("transaction_log")
