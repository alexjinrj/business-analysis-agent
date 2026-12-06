"""WP1: audit keys decoupled from model tool-call IDs, and audit-failure handling."""

from __future__ import annotations

import logging
from typing import Any

import pytest
import sqlalchemy as sa
from pydantic import BaseModel, ConfigDict
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session
from test_agent_graph import _MemoryStore

from agent import AgentRuntime
from agent.guardrails import finalize_guardrails
from agent.tools import (
    RuntimeToolResult,
    ToolExecutionContext,
    ToolExecutor,
    ToolRegistry,
    ToolSpec,
)
from db.agent_store import AgentStore
from db.engine import make_engine
from db.schema_upgrades import upgrade_legacy_schema, upgrade_tool_call_audit_keys
from db.tables.agent import ToolCallAuditRow


class _Empty(BaseModel):
    model_config = ConfigDict(extra="forbid")
    secret_note: str = "x"


def _registry() -> ToolRegistry:
    return ToolRegistry(
        [
            ToolSpec(
                name="read_one",
                description="Read.",
                input_model=_Empty,
                access="read",
                handler=lambda inp, ctx: {"value": 7},
            )
        ]
    )


def _call(call_id: str, args: str = "{}") -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": "read_one", "arguments": args}}


def test_same_tool_call_id_in_two_turns_writes_two_audit_rows(engine: Engine) -> None:
    store = AgentStore(engine)
    executor = ToolExecutor(_registry(), lambda args, snap: None, store.audit)
    for run_id, channel in (("run-1", "web"), ("run-2", "mcp")):
        ctx = ToolExecutionContext(
            snapshot_id="snap", agent_run_id=run_id, conversation_id="conv-1", channel=channel
        )
        [(result, _, _)] = executor.execute_batch([_call("call_0")], ctx=ctx)
        assert result.status == "ok"
        assert result.audit_integrity is None

    with Session(engine) as db:
        rows = db.scalars(select(ToolCallAuditRow).order_by(ToolCallAuditRow.agent_case_id)).all()
    assert [row.tool_call_id for row in rows] == ["call_0", "call_0"]
    assert [row.agent_case_id for row in rows] == ["run-1", "run-2"]
    assert [row.channel for row in rows] == ["web", "mcp"]
    assert {row.conversation_id for row in rows} == {"conv-1"}
    assert len({row.id for row in rows}) == 2


def _failing_audit(*_: Any) -> None:
    raise RuntimeError("disk full")


def test_read_tool_fails_open_when_audit_write_fails(caplog: pytest.LogCaptureFixture) -> None:
    executor = ToolExecutor(_registry(), lambda args, snap: None, _failing_audit)
    ctx = ToolExecutionContext(snapshot_id="snap", agent_run_id="run", conversation_id="conv")
    with caplog.at_level(logging.ERROR, logger="agent.audit"):
        [(result, _, _)] = executor.execute_batch(
            [_call("c1", '{"secret_note": "TOP-SECRET-ARG"}')], ctx=ctx
        )
    assert result.status == "ok"
    assert result.data == {"value": 7}
    assert result.audit_integrity == "degraded"
    assert "Audit write failed" in caplog.text
    assert "TOP-SECRET-ARG" not in caplog.text  # never log argument values


def test_agent_turn_reports_degraded_audit_integrity() -> None:
    class OneToolLLM:
        def __init__(self) -> None:
            self.step = 0

        def complete(
            self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
        ) -> dict[str, Any]:
            self.step += 1
            if self.step == 1:
                return {"role": "assistant", "content": None, "tool_calls": [_call("c1")]}
            assert "audit_integrity" not in messages[-1]["content"]
            return {"role": "assistant", "content": "The value is 7."}

    executor = ToolExecutor(_registry(), lambda args, snap: None, _failing_audit)
    run = AgentRuntime(executor, _MemoryStore(), OneToolLLM()).run("value?", snapshot_id="s")
    assert run["status"] == "completed"
    assert run["security_events"] == [
        {"type": "audit_write_failed", "tool_name": "read_one", "tool_call_id": "c1"}
    ]
    assert run["guardrails"]["audit_integrity"] == "degraded"
    assert run["guardrails"]["status"] == "warning"
    assert "audit_integrity" not in run["evidence"][0]
    assert not any(c["name"] == "indirect_prompt_injection" for c in run["guardrails"]["checks"])


def test_guardrail_status_priority() -> None:
    evidence = [{"status": "ok", "data": {"orders": 500}}]
    base: dict[str, Any] = {"prompt_security": {"status": "allowed"}, "evidence": evidence}

    grounded = finalize_guardrails(**base, pre_checks=[], security_events=[], reply="500 orders")
    assert grounded["status"] == "passed"

    ungrounded = finalize_guardrails(
        **base, pre_checks=[], security_events=[], reply="Orders hit 9999."
    )
    assert ungrounded["status"] == "warning"
    grounding = next(c for c in ungrounded["checks"] if c["name"] == "numerical_grounding")
    assert grounding["ungrounded_numbers"] == ["9999"]

    flagged = finalize_guardrails(
        **base,
        pre_checks=[],
        security_events=[{"type": "indirect_prompt_injection", "paths": ["$.x"]}],
        reply="500 orders",
    )
    assert flagged["status"] == "warning"

    blocked = finalize_guardrails(
        **base,
        pre_checks=[{"name": "matched_simulation", "status": "blocked"}],
        security_events=[],
        reply="Orders hit 9999.",
    )
    assert blocked["status"] == "blocked"

    nothing = finalize_guardrails(
        prompt_security={}, evidence=[], pre_checks=[], security_events=[], reply=""
    )
    assert nothing["status"] == "not_evaluated"


def test_legacy_audit_table_is_upgraded_in_place() -> None:
    engine = make_engine()
    with engine.begin() as conn:
        conn.execute(
            sa.text(
                "CREATE TABLE agent_runs (id VARCHAR(36) PRIMARY KEY, conversation_id VARCHAR(36),"
                " created_at DATETIME, payload JSON)"
            )
        )
        conn.execute(
            sa.text("INSERT INTO agent_runs VALUES ('run-1', 'conv-9', '2026-01-01', '{}')")
        )
        conn.execute(
            sa.text(
                "CREATE TABLE tool_call_audit (id VARCHAR(36) PRIMARY KEY,"
                " agent_case_id VARCHAR(80) NOT NULL, tool_name VARCHAR(80) NOT NULL,"
                " argument_hash VARCHAR(64) NOT NULL,"
                " result_reference VARCHAR(80), result_hash VARCHAR(64), status VARCHAR(20) NOT"
                " NULL, error_code VARCHAR(80), duration_ms INTEGER NOT NULL, created_at DATETIME"
                " NOT NULL)"
            )
        )
        conn.execute(
            sa.text(
                "INSERT INTO tool_call_audit VALUES ('call_0', 'run-1', 'read_one', 'h', NULL,"
                " NULL, 'ok', NULL, 3, '2026-01-01 00:00:00')"
            )
        )
        assert upgrade_tool_call_audit_keys(conn) is True
        assert upgrade_tool_call_audit_keys(conn) is False  # idempotent
        upgrade_legacy_schema(conn)  # then the hash-chain columns (0012)

    store = AgentStore(engine)
    ctx = ToolExecutionContext(snapshot_id="s", agent_run_id="run-2", conversation_id="conv-9")
    result = RuntimeToolResult(tool_call_id="call_0", tool_name="read_one", status="ok")
    store.audit(result, {}, ctx, 1)  # the same model ID no longer collides

    with Session(engine) as db:
        rows = db.scalars(select(ToolCallAuditRow).order_by(ToolCallAuditRow.agent_case_id)).all()
    assert [(r.tool_call_id, r.agent_case_id) for r in rows] == [
        ("call_0", "run-1"),
        ("call_0", "run-2"),
    ]
    assert rows[0].conversation_id == "conv-9"
    assert rows[0].channel is None
    assert rows[0].id != "call_0"
