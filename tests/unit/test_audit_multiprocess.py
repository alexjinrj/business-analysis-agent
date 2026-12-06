"""Several processes (web app, MCP server, CLI) append to one audit chain without forking it."""

from __future__ import annotations

import multiprocessing
from pathlib import Path

import sqlalchemy as sa

from agent.tools.contracts import RuntimeToolResult, ToolExecutionContext
from db.agent_store import AgentStore
from db.audit_chain import verify_chain
from db.engine import create_schema, make_engine, sqlite_url

WRITERS, ROWS = 4, 25


def _write(db_path: str, writer: int) -> None:
    store = AgentStore(make_engine(sqlite_url(db_path)))
    ctx = ToolExecutionContext(
        snapshot_id="snap", agent_run_id=f"run-{writer}", conversation_id="c", channel="mcp"
    )
    for index in range(ROWS):
        result = RuntimeToolResult(
            tool_call_id=f"w{writer}-{index}",
            tool_name="inspect_snapshot",
            status="ok",
            snapshot_id="snap",
        )
        store.audit(result, {}, ctx, 0)


def test_concurrent_processes_keep_one_unbroken_chain(tmp_path: Path) -> None:
    db_path = str(tmp_path / "audit.db")
    engine = make_engine(sqlite_url(db_path))
    create_schema(engine)
    spawn = multiprocessing.get_context("spawn")
    workers = [spawn.Process(target=_write, args=(db_path, n)) for n in range(WRITERS)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=60)
    assert [worker.exitcode for worker in workers] == [0] * WRITERS
    with engine.connect() as conn:
        count = conn.execute(sa.text("SELECT count(*) FROM tool_call_audit")).scalar_one()
        report = verify_chain(conn)
    assert count == WRITERS * ROWS
    assert report.ok, report.describe()
