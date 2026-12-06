from __future__ import annotations

from pathlib import Path

import pytest
import sqlalchemy as sa

from agent.tools import RuntimeToolResult, ToolExecutionContext
from cli.main import main
from db.agent_store import AgentStore
from db.engine import create_schema, make_engine, sqlite_url


def test_audit_verify_reports_tampered_row(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_path = tmp_path / "audit.db"
    engine = make_engine(sqlite_url(db_path))
    create_schema(engine)
    store = AgentStore(engine)
    ctx = ToolExecutionContext(snapshot_id="s", agent_run_id="r", conversation_id="c")
    for i in range(3):
        store.audit(RuntimeToolResult(tool_call_id=f"c{i}", tool_name="t", status="ok"), {}, ctx, 1)

    main(["audit", "verify", "--database", str(db_path)])
    assert "Audit chain OK: 3 rows verified." in capsys.readouterr().out

    with engine.begin() as conn:
        conn.execute(sa.text("UPDATE tool_call_audit SET duration_ms = 999 WHERE seq = 2"))
    with pytest.raises(SystemExit) as exit_info:
        main(["audit", "verify", "--database", str(db_path)])
    assert exit_info.value.code == 1
    out = capsys.readouterr().out
    assert "BROKEN at seq=2" in out
    assert "modified" in out


def test_audit_verify_does_not_write_to_the_database(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_path = tmp_path / "backup.db"
    engine = make_engine(sqlite_url(db_path))
    create_schema(engine)
    ctx = ToolExecutionContext(snapshot_id="s", agent_run_id="r", conversation_id="c")
    AgentStore(engine).audit(
        RuntimeToolResult(tool_call_id="c0", tool_name="t", status="ok"), {}, ctx, 1
    )
    engine.dispose()
    before = db_path.read_bytes()
    db_path.chmod(0o444)  # a read-only backup
    try:
        main(["audit", "verify", "--database", str(db_path)])
    finally:
        db_path.chmod(0o644)
    assert "Audit chain OK: 1 rows verified." in capsys.readouterr().out
    assert db_path.read_bytes() == before
