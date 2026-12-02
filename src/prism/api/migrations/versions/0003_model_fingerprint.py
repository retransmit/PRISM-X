"""The fingerprint of the models that scored a row, beside its bundle id.

A bundle id names a directory, and the offline directory is rewritten by every
retrain; the fingerprint lets a worker refuse to explain a row with models that
replaced the ones that scored it.

Revision ID: 0003
Revises: 0002
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("transaction_log") as batch:
        batch.add_column(sa.Column("model_fingerprint", sa.String(16), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("transaction_log") as batch:
        batch.drop_column("model_fingerprint")
