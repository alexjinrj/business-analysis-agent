"""Indexes for reading simulation events and runs by session, and accounting impacts by run."""

from __future__ import annotations

from alembic import op

from db.schema_upgrades import add_lookup_indexes

revision = "0013_lookup_indexes"
down_revision = "0012_human_approval"
branch_labels = None
depends_on = None


def upgrade() -> None:
    add_lookup_indexes(op.get_bind())


def downgrade() -> None:
    raise NotImplementedError("Restore the database backup taken before upgrading.")
