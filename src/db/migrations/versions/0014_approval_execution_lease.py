"""Execution lease on approval requests, so one caller in any process executes a request."""

from __future__ import annotations

from alembic import op

from db.schema_upgrades import add_approval_execution_lease

revision = "0014_approval_execution_lease"
down_revision = "0013_lookup_indexes"
branch_labels = None
depends_on = None


def upgrade() -> None:
    add_approval_execution_lease(op.get_bind())


def downgrade() -> None:
    raise NotImplementedError("Restore the database backup taken before upgrading.")
