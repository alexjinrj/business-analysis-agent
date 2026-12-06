"""Human approval: approval_requests, purchase_order_drafts, and a hash-chained audit log."""

from __future__ import annotations

from alembic import op

from db.schema_upgrades import upgrade_tool_call_audit_chain
from db.tables import Base

revision = "0012_human_approval"
down_revision = "0011_audit_server_keys"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    for name in ("approval_requests", "purchase_order_drafts"):
        Base.metadata.tables[name].create(bind, checkfirst=True)
    upgrade_tool_call_audit_chain(bind)


def downgrade() -> None:
    raise NotImplementedError("Restore the database backup taken before upgrading.")
