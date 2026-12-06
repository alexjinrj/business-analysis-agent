from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import inspect

from db.engine import make_engine, sqlite_url
from db.tables.agent import AgentRunRow


def test_agent_runs_migration_on_pre_runtime_database(tmp_path: Path) -> None:
    root = Path(__file__).parents[2]
    config = Config(str(root / "src/db/alembic.ini"))
    config.set_main_option("script_location", str(root / "src/db/migrations"))
    url = sqlite_url(tmp_path / "migration.db")
    config.set_main_option("sqlalchemy.url", url)
    command.upgrade(config, "0003_sales_tool_audit")
    engine = make_engine(url)
    try:
        # 0001 uses live Base.metadata, so fresh replay includes today's tables.
        # Remove only this empty new table in the temporary test DB to reproduce
        # the schema of an actual pre-runtime deployment.
        AgentRunRow.__table__.drop(engine, checkfirst=True)
        assert "agent_runs" not in inspect(engine).get_table_names()
        command.upgrade(config, "head")
        assert "agent_runs" in inspect(engine).get_table_names()
        assert "ix_agent_runs_conversation_id" in {
            index["name"] for index in inspect(engine).get_indexes("agent_runs")
        }
    finally:
        engine.dispose()


def test_audit_key_migration_preserves_rows(tmp_path: Path) -> None:
    from sqlalchemy import text

    from db.tables.agent import ToolCallAuditRow

    root = Path(__file__).parents[2]
    config = Config(str(root / "src/db/alembic.ini"))
    config.set_main_option("script_location", str(root / "src/db/migrations"))
    url = sqlite_url(tmp_path / "audit.db")
    config.set_main_option("sqlalchemy.url", url)
    command.upgrade(config, "0010_dataset_imports")
    engine = make_engine(url)
    try:
        # 0001 replays today's metadata; rebuild the pre-0011 audit table to test the upgrade.
        with engine.begin() as conn:
            ToolCallAuditRow.__table__.drop(conn)
            conn.execute(
                text(
                    "CREATE TABLE tool_call_audit (id VARCHAR(36) PRIMARY KEY,"
                    " agent_case_id VARCHAR(80) NOT NULL, tool_name VARCHAR(80) NOT NULL,"
                    " argument_hash VARCHAR(64) NOT NULL, result_reference VARCHAR(80),"
                    " result_hash VARCHAR(64), status VARCHAR(20) NOT NULL,"
                    " error_code VARCHAR(80), duration_ms INTEGER NOT NULL,"
                    " created_at DATETIME NOT NULL)"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO tool_call_audit VALUES ('call_0', 'run-1', 't', 'h', NULL, NULL,"
                    " 'ok', NULL, 1, '2026-01-01 00:00:00')"
                )
            )
        command.upgrade(config, "head")
        columns = {c["name"] for c in inspect(engine).get_columns("tool_call_audit")}
        assert {"tool_call_id", "channel", "conversation_id"} <= columns
        with engine.connect() as conn:
            rows = conn.execute(text("SELECT id, tool_call_id FROM tool_call_audit")).all()
        assert len(rows) == 1
        assert rows[0].tool_call_id == "call_0"
        assert rows[0].id != "call_0"
        from db.audit_chain import verify_chain

        with engine.connect() as conn:  # 0012 chained the pre-existing row
            assert verify_chain(conn).ok
        assert {"approval_requests", "purchase_order_drafts"} <= set(
            inspect(engine).get_table_names()
        )
    finally:
        engine.dispose()


def test_database_stamped_at_a_removed_revision_still_upgrades(tmp_path: Path) -> None:
    """0005-0007 (CRM, workbench) were removed from the code; databases may still be there."""

    root = Path(__file__).parents[2]
    config = Config(str(root / "src/db/alembic.ini"))
    config.set_main_option("script_location", str(root / "src/db/migrations"))
    config.set_main_option("sqlalchemy.url", sqlite_url(tmp_path / "old.db"))
    command.upgrade(config, "0004_agent_runs")
    command.stamp(config, "0007_workbench_items")
    command.upgrade(config, "head")  # failed with "Can't locate revision" before
    engine = make_engine(sqlite_url(tmp_path / "old.db"))
    try:
        indexes = {i["name"] for i in inspect(engine).get_indexes("accounting_impacts")}
        assert "ix_accounting_impacts_simulation_run_id" in indexes  # 0013
        columns = {c["name"] for c in inspect(engine).get_columns("approval_requests")}
        assert {"execution_owner", "execution_lease_until"} <= columns  # 0014
    finally:
        engine.dispose()


def test_approval_lease_columns_are_added_to_an_older_table(tmp_path: Path) -> None:
    from db.engine import create_schema

    engine = make_engine(sqlite_url(tmp_path / "older.db"))
    try:
        with engine.begin() as conn:  # approval_requests as 0012 created it
            conn.exec_driver_sql("CREATE TABLE approval_requests (id VARCHAR(36) PRIMARY KEY)")
        create_schema(engine)
        create_schema(engine)  # idempotent
        columns = {c["name"] for c in inspect(engine).get_columns("approval_requests")}
        assert {"execution_owner", "execution_lease_until"} <= columns
    finally:
        engine.dispose()
