"""Audit rows get a server-generated key; record tool_call_id, channel and conversation_id."""

from __future__ import annotations

from alembic import op

from db.schema_upgrades import upgrade_tool_call_audit_keys

revision = "0011_audit_server_keys"
down_revision = "0010_dataset_imports"
branch_labels = None
depends_on = None


def upgrade() -> None:
    upgrade_tool_call_audit_keys(op.get_bind())


def downgrade() -> None:
    raise NotImplementedError("Restore the database backup taken before upgrading.")
