"""Bridge for a removed revision (CRM proposals).

Databases created by older versions of the app may be stamped at this revision, so the chain
keeps it. Its tables are no longer used; upgrading through it changes nothing.
"""

from __future__ import annotations

revision = "0005_crm_proposals"
down_revision = "0004_agent_runs"
branch_labels = None
depends_on = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
