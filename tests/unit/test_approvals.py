"""WP2: act tools only ever become approval requests; decisions are bound, single and audited."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from threading import Lock
from typing import Any

import pytest
import sqlalchemy as sa
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import Engine
from test_agent_graph import _MemoryStore

from agent import AgentRuntime
from agent.tools import ToolExecutionContext, ToolExecutor, ToolRegistry, ToolSpec
from api.approval_service import ApprovalExpired, ApprovalService
from db.agent_store import AgentStore
from db.approval_store import ApprovalStore
from db.audit_chain import verify_chain
from db.engine import create_schema, make_engine, sqlite_url


class _OrderInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sku: str
    quantity: int = Field(ge=1, le=100)


class _Harness:
    def __init__(self, engine: Engine, *, audit_ok: bool = True) -> None:
        self.engine = engine
        self.executed: list[dict[str, Any]] = []
        self._lock = Lock()
        self.now = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
        self.audit_store = AgentStore(engine)
        self.approvals = ApprovalStore(engine)
        self.audit_ok = audit_ok

        def preview(inp: _OrderInput, ctx: ToolExecutionContext) -> dict[str, Any]:
            if inp.sku == "NOPE":
                raise ValueError("SKU 'NOPE' does not exist in the current snapshot.")
            return {"summary": f"Order {inp.quantity} x {inp.sku}", "risk_notes": ["test"]}

        def handler(inp: _OrderInput, ctx: ToolExecutionContext) -> dict[str, Any]:
            with self._lock:
                self.executed.append({"sku": inp.sku, "approval_id": ctx.approval_id})
            return {"draft": inp.sku}

        def audit(*args: Any) -> None:
            if not self.audit_ok:
                raise RuntimeError("audit down")
            self.audit_store.audit(*args)

        self.registry = ToolRegistry(
            [
                ToolSpec(
                    name="place_order",
                    description="Order.",
                    input_model=_OrderInput,
                    access="act",
                    handler=handler,
                    requires_approval=True,
                    preview=preview,
                ),
                ToolSpec(
                    name="read_stock",
                    description="Read.",
                    input_model=_OrderInput,
                    access="read",
                    handler=lambda inp, ctx: {"on_hand": 3},
                ),
            ]
        )
        self.executor = ToolExecutor(
            self.registry,
            lambda args, snap: None,
            audit,
            approvals=self.approvals,
            clock=lambda: self.now,
        )
        self.snapshot = "snap-1"
        self.service = ApprovalService(
            self.approvals, self.executor, lambda: self.snapshot, clock=lambda: self.now
        )

    def propose(self, sku: str = "SKU-1", quantity: int = 5) -> Any:
        ctx = ToolExecutionContext(
            snapshot_id="snap-1", agent_run_id="run-1", conversation_id="conv-1", channel="web"
        )
        call = {
            "id": "call_0",
            "type": "function",
            "function": {
                "name": "place_order",
                "arguments": f'{{"sku": "{sku}", "quantity": {quantity}}}',
            },
        }
        [(result, _, _)] = self.executor.execute_batch([call], ctx=ctx)
        return result

    def audit_rows(self) -> list[Any]:
        with self.engine.connect() as conn:
            return list(
                conn.execute(
                    sa.text(
                        "SELECT tool_call_id, status, approval_id, channel FROM tool_call_audit"
                        " ORDER BY seq"
                    )
                )
            )


@pytest.fixture
def file_engine(tmp_path: Path) -> Engine:
    engine = make_engine(sqlite_url(tmp_path / "approvals.db"))
    create_schema(engine)
    return engine


def test_act_tool_never_executes_without_approval(file_engine: Engine) -> None:
    h = _Harness(file_engine)
    result = h.propose()
    assert result.status == "pending_approval"
    assert result.data["executed"] is False
    assert h.executed == []

    request = h.approvals.get(result.approval_id)
    assert request is not None
    assert request["status"] == "pending"
    assert request["arguments"] == {"sku": "SKU-1", "quantity": 5}
    assert request["expires_at"] == (h.now + timedelta(hours=24)).isoformat()
    assert [tuple(r) for r in h.audit_rows()] == [
        ("call_0", "pending_approval", result.approval_id, "web")
    ]


def test_registry_requires_act_tools_to_need_approval() -> None:
    with pytest.raises(ValueError, match="require approval"):
        ToolRegistry(
            [
                ToolSpec(
                    name="sneaky",
                    description="x",
                    input_model=_OrderInput,
                    access="act",
                    handler=lambda inp, ctx: {},
                )
            ]
        )


def test_only_one_action_per_batch(file_engine: Engine) -> None:
    h = _Harness(file_engine)
    ctx = ToolExecutionContext(snapshot_id="snap-1", agent_run_id="r", conversation_id="c")
    calls = [
        {
            "id": f"c{i}",
            "type": "function",
            "function": {"name": "place_order", "arguments": '{"sku": "A", "quantity": 1}'},
        }
        for i in range(2)
    ]
    first, second = (r for r, _, _ in h.executor.execute_batch(calls, ctx=ctx))
    assert first.status == "pending_approval"
    assert second.error_code == "ACCESS_DENIED"
    assert len(h.approvals.list_requests()) == 1


def test_invalid_reference_is_rejected_at_proposal(file_engine: Engine) -> None:
    h = _Harness(file_engine)
    result = h.propose(sku="NOPE")
    assert result.status == "error"
    assert result.error_code == "INVALID_ARGUMENTS"
    assert h.approvals.list_requests() == []


def test_audit_failure_fails_closed_for_act(file_engine: Engine) -> None:
    h = _Harness(file_engine, audit_ok=False)
    result = h.propose()
    assert result.status == "error"
    assert result.error_code == "AUDIT_UNAVAILABLE"
    assert h.approvals.list_requests() == []  # no request without its audit record
    assert h.executed == []


def test_approval_executes_once_and_audit_chains_three_steps(file_engine: Engine) -> None:
    h = _Harness(file_engine)
    approval_id = h.propose().approval_id

    outcome = h.service.decide(approval_id, decision="approve", reason="ok", decided_by="Ana")
    assert outcome["already_decided"] is False
    assert outcome["snapshot_changed"] is False
    assert outcome["approval"]["status"] == "executed"
    assert outcome["approval"]["decided_by_claimed"] == "Ana"
    assert outcome["approval"]["decided_by_verified"] is False
    assert h.executed == [{"sku": "SKU-1", "approval_id": approval_id}]

    again = h.service.decide(approval_id, decision="reject", reason="oops", decided_by="Bo")
    assert again["already_decided"] is True
    assert again["approval"]["status"] == "executed"
    assert len(h.executed) == 1

    statuses = [(r.status, r.approval_id) for r in h.audit_rows()]
    assert statuses == [
        ("pending_approval", approval_id),
        ("approved", approval_id),
        ("ok", approval_id),
    ]
    with file_engine.connect() as conn:
        assert verify_chain(conn).ok


def test_rejection_never_executes(file_engine: Engine) -> None:
    h = _Harness(file_engine)
    approval_id = h.propose().approval_id
    outcome = h.service.decide(approval_id, decision="reject", reason="no", decided_by="Ana")
    assert outcome["approval"]["status"] == "rejected"
    assert h.executed == []


def test_changed_arguments_are_not_executed(file_engine: Engine) -> None:
    h = _Harness(file_engine)
    approval_id = h.propose(quantity=5).approval_id
    with file_engine.begin() as conn:  # someone edits the stored request after it was shown
        conn.execute(
            sa.text("UPDATE approval_requests SET arguments = :args WHERE id = :id"),
            {"args": '{"sku": "SKU-1", "quantity": 99}', "id": approval_id},
        )
    outcome = h.service.decide(approval_id, decision="approve", reason="ok", decided_by="Ana")
    assert outcome["approval"]["status"] == "failed"
    assert outcome["execution"]["error_code"] == "ARGUMENTS_MISMATCH"
    assert h.executed == []


def test_expired_request_cannot_be_approved(file_engine: Engine) -> None:
    h = _Harness(file_engine)
    approval_id = h.propose().approval_id
    h.now += timedelta(hours=25)
    with pytest.raises(ApprovalExpired):
        h.service.decide(approval_id, decision="approve", reason="late", decided_by="Ana")
    assert h.approvals.get(approval_id)["status"] == "expired"  # type: ignore[index]
    assert h.executed == []


def test_concurrent_decisions_execute_once(file_engine: Engine) -> None:
    h = _Harness(file_engine)
    approval_id = h.propose().approval_id

    def decide(i: int) -> dict[str, Any]:
        return h.service.decide(
            approval_id, decision="approve", reason=f"r{i}", decided_by=f"user{i}"
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(decide, range(8)))
    assert sum(not o["already_decided"] for o in outcomes) == 1
    assert len(h.executed) == 1
    assert h.approvals.get(approval_id)["status"] == "executed"  # type: ignore[index]


def test_decision_audit_failure_blocks_execution(file_engine: Engine) -> None:
    h = _Harness(file_engine)
    approval_id = h.propose().approval_id
    h.audit_ok = False
    outcome = h.service.decide(approval_id, decision="approve", reason="ok", decided_by="Ana")
    assert outcome["approval"]["status"] == "failed"
    assert outcome["approval"]["result"]["error_code"] == "AUDIT_UNAVAILABLE"
    assert h.executed == []


def test_snapshot_change_is_reported_and_revalidated(file_engine: Engine) -> None:
    h = _Harness(file_engine)
    approval_id = h.propose().approval_id
    h.snapshot = "snap-2"
    outcome = h.service.decide(approval_id, decision="approve", reason="ok", decided_by="Ana")
    assert outcome["snapshot_changed"] is True
    assert outcome["approval"]["status"] == "executed"
    assert outcome["execution"]["snapshot_id"] == "snap-2"


def test_audit_chain_detects_tampering_and_deletion(file_engine: Engine) -> None:
    h = _Harness(file_engine)
    for sku in ("A", "B", "C"):
        h.propose(sku=sku)
    with file_engine.connect() as conn:
        report = verify_chain(conn)
    assert report.ok and report.rows_checked == 3

    with file_engine.begin() as conn:
        conn.execute(sa.text("UPDATE tool_call_audit SET status = 'ok' WHERE seq = 2"))
    with file_engine.connect() as conn:
        report = verify_chain(conn)
    assert not report.ok
    assert report.seq == 2
    assert "modified" in (report.problem or "")

    with file_engine.begin() as conn:
        conn.execute(sa.text("DELETE FROM tool_call_audit WHERE seq = 2"))
    with file_engine.connect() as conn:
        report = verify_chain(conn)
    assert not report.ok
    assert report.seq == 3
    assert "missing" in (report.problem or "")


def test_agent_turn_stops_proposing_after_pending_approval(file_engine: Engine) -> None:
    h = _Harness(file_engine)
    seen_tools: list[set[str]] = []

    class ProposingLLM:
        def __init__(self) -> None:
            self.step = 0

        def complete(
            self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
        ) -> dict[str, Any]:
            self.step += 1
            seen_tools.append({t["function"]["name"] for t in tools})
            if self.step == 1:
                return {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call-po",
                            "type": "function",
                            "function": {
                                "name": "place_order",
                                "arguments": '{"sku": "A", "quantity": 2}',
                            },
                        }
                    ],
                }
            return {
                "role": "assistant",
                "content": "I submitted the order for approval; it has not been executed.",
            }

    events: list[dict[str, Any]] = []
    memory = _MemoryStore()
    runtime = AgentRuntime(h.executor, memory, ProposingLLM())
    for event in runtime.stream("Reorder A", snapshot_id="snap-1"):
        events.append(event)
    done = next(e for e in events if e["type"] == "done")["payload"]

    assert seen_tools[0] == {"place_order", "read_stock"}
    assert seen_tools[1] == {"read_stock"}  # no act tool after the pending approval
    approval_event = next(e for e in events if e["type"] == "approval_required")
    assert approval_event["summary"] == "Order 2 x A"
    assert done["approvals"][0]["approval_id"] == approval_event["approval_id"]
    assert done["approvals"][0]["status"] == "pending"
    honesty = next(c for c in done["guardrails"]["checks"] if c["name"] == "approval_honesty")
    assert honesty["status"] == "passed"
    digest = done["evidence_digests"][0]
    assert digest["approval_id"] == approval_event["approval_id"]
    assert digest["approval_status"] == "pending"
    assert h.executed == []


def test_next_turn_memory_sees_the_decision(file_engine: Engine) -> None:
    h = _Harness(file_engine)
    store = AgentStore(file_engine)
    approval_id = h.propose().approval_id
    store.save(
        {
            "agent_run_id": "run-1",
            "conversation_id": "conv-1",
            "status": "completed",
            "echo": "Reorder",
            "reply": "Submitted for approval.",
            "evidence_digests": [
                {
                    "tool_name": "place_order",
                    "status": "pending_approval",
                    "summary": "Order 5 x SKU-1",
                    "approval_id": approval_id,
                    "approval_status": "pending",
                }
            ],
        }
    )
    h.service.decide(approval_id, decision="approve", reason="ok", decided_by="Ana")
    [turn] = store.recent_turns("conv-1")
    assert turn.evidence_digests[0].approval_status == "executed"

    from agent.memory import build_context_messages

    history = build_context_messages([turn])
    assert f"approval request {approval_id}" in history[1]["content"]
    assert "status=executed" in history[1]["content"]


def test_unexpected_failure_after_the_claim_marks_the_request_failed(
    file_engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(file_engine)
    approval_id = h.propose().approval_id

    def crash(**_: Any) -> Any:
        raise RuntimeError("disk full")

    monkeypatch.setattr(h.executor, "execute_approved", crash)
    with pytest.raises(RuntimeError):
        h.service.decide(approval_id, decision="approve", reason="ok", decided_by="me")
    stored = h.approvals.get(approval_id)
    assert stored is not None
    assert stored["status"] == "failed"  # not stuck in "approved" with no result
    assert stored["result"]["error_code"] == "TOOL_FAILED"
    again = h.service.decide(approval_id, decision="approve", reason="ok", decided_by="me")
    assert again["already_decided"] is True
    assert again["approval"]["status"] == "failed"


def test_request_that_cannot_be_saved_is_reported_once_as_failed(
    file_engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(file_engine)

    def broken(_: Any) -> None:
        raise RuntimeError("database is locked")

    monkeypatch.setattr(h.approvals, "create", broken)
    result = h.propose()
    assert result.status == "error"
    assert result.error_code == "TOOL_FAILED"
    # the proposal row, then the failure: no second TOOL_FAILED row from the outer handler
    assert [(r.status, r.approval_id) for r in h.audit_rows()] == [
        ("pending_approval", h.audit_rows()[0].approval_id),
        ("error", None),
    ]


def test_draft_order_numbers_do_not_collide_on_a_shared_prefix(file_engine: Engine) -> None:
    store = ApprovalStore(file_engine)
    now = datetime(2026, 12, 1, tzinfo=UTC)
    numbers = []
    for approval_id in ("approval-001", "approval-002"):  # same first 8 characters
        draft = store.save_purchase_order_draft(
            approval_id=approval_id, supplier_number="S", sku="K", quantity=1,
            unit_cost=Decimal("1"), estimated_amount=Decimal("1"), order_date=now,
            due_date=now, priority=0, snapshot_id="snap",
        )
        numbers.append(draft["order_number"])
    assert len(set(numbers)) == 2
    assert all(len(n) <= 40 for n in numbers)
