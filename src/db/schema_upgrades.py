"""In-place upgrades shared by Alembic migrations and ``create_schema``.

Databases created by ``create_schema`` (``Base.metadata.create_all``) carry no Alembic
version, and ``create_all`` never alters an existing table. Each upgrade here is idempotent:
it inspects the live table and only changes what is missing, so it is safe to run from a
migration, on every startup, or both.
"""

from __future__ import annotations

from uuid import uuid4

import sqlalchemy as sa
from sqlalchemy.engine import Connection

_AUDIT_COLUMNS = (
    "id",
    "tool_call_id",
    "channel",
    "conversation_id",
    "agent_case_id",
    "tool_name",
    "argument_hash",
    "result_reference",
    "result_hash",
    "status",
    "error_code",
    "duration_ms",
    "created_at",
)


def _columns(conn: Connection, table: str) -> set[str]:
    inspector = sa.inspect(conn)
    if table not in inspector.get_table_names():
        return set()
    return {column["name"] for column in inspector.get_columns(table)}


def upgrade_tool_call_audit_keys(conn: Connection) -> bool:
    """Give ``tool_call_audit`` a server-generated primary key (0011).

    The old primary key was the model's tool-call ID, which can repeat across turns. Old IDs
    move to ``tool_call_id``; ``conversation_id`` is filled from ``agent_runs`` where known;
    ``channel`` stays NULL for legacy rows (it was never recorded). Returns True if changed.
    """

    columns = _columns(conn, "tool_call_audit")
    if not columns or "tool_call_id" in columns:
        return False

    legacy = conn.execute(sa.text("SELECT * FROM tool_call_audit")).mappings().all()
    conversations: dict[str, str] = {}
    if "agent_runs" in sa.inspect(conn).get_table_names():
        conversations = {
            str(row.id): str(row.conversation_id)
            for row in conn.execute(sa.text("SELECT id, conversation_id FROM agent_runs"))
        }

    conn.execute(sa.text("ALTER TABLE tool_call_audit RENAME TO tool_call_audit_legacy"))
    for index in sa.inspect(conn).get_indexes("tool_call_audit_legacy"):
        if index.get("name"):
            conn.execute(sa.text(f'DROP INDEX IF EXISTS "{index["name"]}"'))
    conn.execute(
        sa.text(
            """
            CREATE TABLE tool_call_audit (
                id VARCHAR(36) NOT NULL PRIMARY KEY,
                tool_call_id VARCHAR(120) NOT NULL,
                channel VARCHAR(10),
                conversation_id VARCHAR(36),
                agent_case_id VARCHAR(80) NOT NULL,
                tool_name VARCHAR(80) NOT NULL,
                argument_hash VARCHAR(64) NOT NULL,
                result_reference VARCHAR(80),
                result_hash VARCHAR(64),
                status VARCHAR(20) NOT NULL,
                error_code VARCHAR(80),
                duration_ms INTEGER NOT NULL,
                created_at DATETIME NOT NULL
            )
            """
        )
    )
    conn.execute(
        sa.text("CREATE INDEX ix_tool_call_audit_tool_call_id ON tool_call_audit (tool_call_id)")
    )
    if legacy:
        insert = sa.text(
            f"INSERT INTO tool_call_audit ({', '.join(_AUDIT_COLUMNS)}) VALUES "
            f"({', '.join(':' + name for name in _AUDIT_COLUMNS)})"
        )
        conn.execute(
            insert,
            [
                {
                    **{name: row.get(name) for name in _AUDIT_COLUMNS},
                    "id": str(uuid4()),
                    "tool_call_id": row["id"],
                    "channel": None,
                    "conversation_id": conversations.get(str(row["agent_case_id"])),
                }
                for row in legacy
            ],
        )
    conn.execute(sa.text("DROP TABLE tool_call_audit_legacy"))
    return True


def upgrade_tool_call_audit_chain(conn: Connection) -> bool:
    """Add ``approval_id`` and the hash-chain columns, then chain any unchained rows (0012).

    Unchained rows (existing audit history) are appended to the chain in ``created_at``
    order, so verification covers them from now on. Returns True if anything changed.
    """

    from db.audit_chain import GENESIS_HASH, compute_row_hash

    columns = _columns(conn, "tool_call_audit")
    if not columns:
        return False
    changed = False
    for name, ddl in (
        ("approval_id", "VARCHAR(36)"),
        ("seq", "INTEGER"),
        ("prev_hash", "VARCHAR(64)"),
        ("row_hash", "VARCHAR(64)"),
    ):
        if name not in columns:
            conn.execute(sa.text(f"ALTER TABLE tool_call_audit ADD COLUMN {name} {ddl}"))
            changed = True
    if changed:
        conn.execute(
            sa.text(
                "CREATE UNIQUE INDEX IF NOT EXISTS ix_tool_call_audit_seq ON tool_call_audit (seq)"
            )
        )
        conn.execute(
            sa.text(
                "CREATE INDEX IF NOT EXISTS ix_tool_call_audit_approval_id"
                " ON tool_call_audit (approval_id)"
            )
        )

    last = conn.execute(
        sa.text(
            "SELECT seq, row_hash FROM tool_call_audit WHERE seq IS NOT NULL"
            " ORDER BY seq DESC LIMIT 1"
        )
    ).first()
    seq = int(last.seq) if last else 0
    prev = str(last.row_hash) if last else GENESIS_HASH
    unchained = conn.execute(
        sa.text("SELECT * FROM tool_call_audit WHERE seq IS NULL ORDER BY created_at, id")
    ).mappings().all()
    for row in unchained:
        seq += 1
        values = {**row, "seq": seq}
        row_hash = compute_row_hash(prev, values)
        conn.execute(
            sa.text(
                "UPDATE tool_call_audit SET seq = :seq, prev_hash = :prev, row_hash = :hash"
                " WHERE id = :id"
            ),
            {"seq": seq, "prev": prev, "hash": row_hash, "id": row["id"]},
        )
        prev = row_hash
    return changed or bool(unchained)


# Lookup indexes added after their tables (0013): runs and events are read by session, and
# accounting impacts by run.
_LOOKUP_INDEXES = (
    ("simulation_events", "simulation_session_id"),
    ("simulation_runs", "simulation_session_id"),
    ("accounting_impacts", "simulation_run_id"),
)


def add_lookup_indexes(conn: Connection) -> None:
    tables = set(sa.inspect(conn).get_table_names())
    for table, column in _LOOKUP_INDEXES:
        if table in tables:
            conn.execute(
                sa.text(f"CREATE INDEX IF NOT EXISTS ix_{table}_{column} ON {table} ({column})")
            )


# The execution lease on approval requests (0014): which caller executes an approved request.
_APPROVAL_LEASE_COLUMNS = (
    ("execution_owner", "VARCHAR(36)"),
    ("execution_lease_until", "DATETIME"),
)


def add_approval_execution_lease(conn: Connection) -> None:
    present = _columns(conn, "approval_requests")
    if not present:
        return  # created later by create_all, with the columns
    for name, sql_type in _APPROVAL_LEASE_COLUMNS:
        if name not in present:
            conn.execute(sa.text(f"ALTER TABLE approval_requests ADD COLUMN {name} {sql_type}"))


def upgrade_legacy_schema(conn: Connection) -> None:
    """Apply every in-place upgrade (idempotent)."""

    upgrade_tool_call_audit_keys(conn)
    upgrade_tool_call_audit_chain(conn)
    add_lookup_indexes(conn)
    add_approval_execution_lease(conn)
