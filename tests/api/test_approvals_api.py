"""WP2 end to end: the agent proposes a purchase order, a human decides, a draft is exported.

The business tables are hashed before and after: approving must not change them.
"""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from api.app import create_app
from api.settings import Settings
from db.audit_chain import verify_chain
from db.tables import Base

LOCAL_CLIENT = ("127.0.0.1", 50000)  # write endpoints accept loopback peers only

DEMO_DIR = Path(__file__).parents[2] / "datasets/adventureworks_demo"
SKU, SUPPLIER = "TI-M823", "SPORTFA0001"


def _business_hash(client: TestClient) -> str:
    engine = client.app.state.context.engine  # type: ignore[attr-defined]
    business = sorted(
        mapper.local_table.name
        for mapper in Base.registry.mappers
        if mapper.class_.__module__ == "db.tables.business"
    )
    digest = sha256()
    with engine.connect() as conn:
        for table in business:
            rows = conn.execute(sa.text(f"SELECT * FROM {table} ORDER BY 1")).all()
            digest.update(json.dumps([list(r) for r in rows], default=str).encode())
    return digest.hexdigest()


class _ProposingLLM:
    """Round 1: propose a purchase order. Round 2: answer honestly."""

    model = "scripted"

    def __init__(self, arguments: dict[str, Any]) -> None:
        self.arguments = arguments
        self.calls = 0

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Any:
        self.calls += 1
        if self.calls % 2 == 1:
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_0",  # same ID every turn, as some endpoints do
                        "type": "function",
                        "function": {
                            "name": "propose_purchase_order",
                            "arguments": json.dumps(self.arguments),
                        },
                    }
                ],
            }
        return {
            "role": "assistant",
            "content": "I submitted a purchase order for approval. It has not been executed.",
        }


def _propose(client: TestClient, **overrides: Any) -> dict[str, Any]:
    arguments = {
        "supplier_number": SUPPLIER,
        "sku": SKU,
        "quantity": 120,
        "reason": "Stock below reorder point.",
        **overrides,
    }
    client.app.state.runtime.llm_client = _ProposingLLM(arguments)  # type: ignore[attr-defined]
    run = client.post("/api/assistant", json={"message": "Reorder stock"}).json()
    assert run["status"] == "completed"
    return run


def test_propose_list_approve_execute_export(client: TestClient) -> None:
    before = _business_hash(client)
    run = _propose(client)
    [approval] = run["approvals"]
    approval_id = approval["approval_id"]
    assert "Purchase 120 x TI-M823" in approval["summary"]

    pending = client.get("/api/v1/approvals", params={"status": "pending"}).json()
    assert [a["approval_id"] for a in pending["approvals"]] == [approval_id]

    detail = client.get(f"/api/v1/approvals/{approval_id}").json()
    assert detail["arguments"]["quantity"] == 120
    assert len(detail["arguments_hash"]) == 64
    assert detail["snapshot_id"] == run["snapshot_id"]
    assert detail["agent_run_url"] == f"/api/assistant/runs/{run['agent_run_id']}"
    assert detail["snapshot_changed"] is False
    assert detail["drafts"] == []

    decided = client.post(
        f"/api/v1/approvals/{approval_id}/decision",
        json={"decision": "approve", "reason": "Needed", "decided_by": "Ops lead"},
    )
    assert decided.status_code == 200
    body = decided.json()
    assert body["approval"]["status"] == "executed"
    assert body["approval"]["decided_by_claimed"] == "Ops lead"
    assert "not authenticated" in body["approval"]["identity_note"]
    draft = body["execution"]["data"]["purchase_order_draft"]
    assert draft["status"] == "approved"
    assert draft["quantity"] == 120

    repeat = client.post(
        f"/api/v1/approvals/{approval_id}/decision",
        json={"decision": "approve", "reason": "again", "decided_by": "Ops lead"},
    ).json()
    assert repeat["already_decided"] is True

    exported = client.get("/api/v1/purchase-order-drafts.csv")
    assert exported.headers["content-type"].startswith("text/csv")
    rows = list(csv.reader(io.StringIO(exported.text)))
    template = (DEMO_DIR / "purchase_orders.csv").read_text().splitlines()[0].split(",")
    assert rows[0] == template
    assert rows[1][1:5] == [SUPPLIER, SKU, "120", draft["unit_cost"]]
    assert rows[1][7] == "open" and rows[1][10] == approval_id

    assert _business_hash(client) == before  # approval wrote side records only

    engine = client.app.state.context.engine  # type: ignore[attr-defined]
    with engine.connect() as conn:
        trail = conn.execute(
            sa.text(
                "SELECT status, channel FROM tool_call_audit WHERE approval_id = :id ORDER BY seq"
            ),
            {"id": approval_id},
        ).all()
        assert [tuple(r) for r in trail] == [
            ("pending_approval", "api"),
            ("approved", "api"),
            ("ok", "api"),
        ]
        assert verify_chain(conn).ok


def test_reject_and_repeated_tool_call_ids(client: TestClient) -> None:
    first = _propose(client)["approvals"][0]["approval_id"]
    second = _propose(client)["approvals"][0]["approval_id"]  # same model call ID "call_0"
    assert first != second

    rejected = client.post(
        f"/api/v1/approvals/{second}/decision",
        json={"decision": "reject", "reason": "Not now", "decided_by": "Ops lead"},
    ).json()
    assert rejected["approval"]["status"] == "rejected"
    assert rejected["execution"] is None
    assert client.get("/api/v1/purchase-order-drafts").json()["count"] == 0


def test_snapshot_change_is_flagged(client: TestClient) -> None:
    approval_id = _propose(client)["approvals"][0]["approval_id"]
    context = client.app.state.context  # type: ignore[attr-defined]
    latest = context.snapshots.latest_business_timestamp()
    context.refresh_base_snapshot(latest + timedelta(hours=1))

    assert client.get(f"/api/v1/approvals/{approval_id}").json()["snapshot_changed"] is True
    body = client.post(
        f"/api/v1/approvals/{approval_id}/decision",
        json={"decision": "approve", "reason": "ok", "decided_by": "Ops lead"},
    ).json()
    assert body["snapshot_changed"] is True
    assert body["approval"]["status"] == "executed"
    assert body["execution"]["snapshot_id"] == context.base_snapshot_id


def test_unknown_sku_and_limits_are_rejected_at_proposal(client: TestClient) -> None:
    executor = client.app.state.runtime.executor  # type: ignore[attr-defined]
    from agent.tools import ToolExecutionContext

    ctx = ToolExecutionContext(
        snapshot_id=client.app.state.context.base_snapshot_id,  # type: ignore[attr-defined]
        agent_run_id="r",
        conversation_id="c",
    )
    for arguments, message in (
        ({"sku": "NO-SUCH-SKU"}, "does not exist"),
        ({"supplier_number": "NOBODY"}, "does not exist"),
        ({"quantity": 999_999}, "Quantity must be between"),
    ):
        call = {
            "supplier_number": SUPPLIER,
            "sku": SKU,
            "quantity": 10,
            "reason": "x",
            **arguments,
        }
        result, _ = executor.execute_one(
            call_id="c1", tool_name="propose_purchase_order", raw_arguments=call, ctx=ctx
        )
        assert result.error_code == "INVALID_ARGUMENTS"
        assert message in (result.error_message or "")
    assert client.get("/api/v1/approvals").json()["count"] == 0


def test_expired_request_returns_409(client: TestClient) -> None:
    approval_id = _propose(client)["approvals"][0]["approval_id"]
    engine = client.app.state.context.engine  # type: ignore[attr-defined]
    with engine.begin() as conn:
        conn.execute(
            sa.text("UPDATE approval_requests SET expires_at = '2000-01-01 00:00:00.000000'")
        )
    response = client.post(
        f"/api/v1/approvals/{approval_id}/decision",
        json={"decision": "approve", "reason": "late", "decided_by": "Ops lead"},
    )
    assert response.status_code == 409
    assert client.get(f"/api/v1/approvals/{approval_id}").json()["status"] == "expired"


@pytest.fixture
def token_client(tmp_path: Path) -> Iterator[TestClient]:
    settings = Settings(
        db_path=tmp_path / "t.db",
        host="0.0.0.0",
        host_port=8000,
        demo_data_dir=DEMO_DIR,
        upload_token="local-test-token",
    )
    with TestClient(create_app(settings), client=LOCAL_CLIENT) as test_client:
        yield test_client


def test_decision_requires_token_when_configured(token_client: TestClient) -> None:
    approval_id = _propose(token_client)["approvals"][0]["approval_id"]
    payload = {"decision": "approve", "reason": "ok", "decided_by": "Ops lead"}
    url = f"/api/v1/approvals/{approval_id}/decision"
    assert token_client.post(url, json=payload).status_code == 403
    ok = token_client.post(url, json=payload, headers={"X-Upload-Token": "local-test-token"})
    assert ok.status_code == 200


def _crash_after_claim(
    client: TestClient, approval_id: str, *, lease_left: timedelta = timedelta(seconds=-1)
) -> None:
    """What a process that stopped between storing the decision and executing leaves.

    By default its execution lease has already lapsed, as it has some time after a crash.
    """

    store = client.app.state.approvals  # type: ignore[attr-defined]
    now = datetime.now(UTC)
    assert store.claim_decision(
        approval_id, decision="approved", reason="ok", decided_by_claimed="Ops lead",
        now=now, owner="crashed-process", lease_until=now + lease_left,
    )
    stored = store.get(approval_id)
    assert stored["status"] == "approved" and stored["result"] is None


def test_interrupted_approval_resumes_when_decided_again(client: TestClient) -> None:
    approval_id = _propose(client)["approvals"][0]["approval_id"]
    _crash_after_claim(client, approval_id)
    payload = {"decision": "approve", "reason": "ok", "decided_by": "Ops lead"}
    body = client.post(f"/api/v1/approvals/{approval_id}/decision", json=payload).json()
    assert body["already_decided"] is True and body["resumed"] is True
    assert body["approval"]["status"] == "executed"
    again = client.post(f"/api/v1/approvals/{approval_id}/decision", json=payload).json()
    assert again.get("resumed") is None  # finished: a repeat changes nothing
    assert len(client.app.state.approvals.drafts(approval_id)) == 1  # type: ignore[attr-defined]


def test_interrupted_approval_resumes_at_startup(settings: Settings) -> None:
    with TestClient(create_app(settings), client=LOCAL_CLIENT) as first:
        approval_id = _propose(first)["approvals"][0]["approval_id"]
        _crash_after_claim(first, approval_id)
    with TestClient(create_app(settings), client=LOCAL_CLIENT) as restarted:
        stored = restarted.get(f"/api/v1/approvals/{approval_id}").json()
        assert stored["status"] == "executed"
        assert len(stored["drafts"]) == 1


def test_running_an_approved_action_twice_keeps_one_draft(client: TestClient) -> None:
    store = client.app.state.approvals  # type: ignore[attr-defined]
    now = datetime.now(UTC)
    args = {"approval_id": "a-1", "supplier_number": SUPPLIER, "sku": SKU, "quantity": 1,
            "unit_cost": Decimal("1"), "estimated_amount": Decimal("1"), "order_date": now,
            "due_date": now, "priority": 0, "snapshot_id": "s"}
    first, second = store.save_purchase_order_draft(**args), store.save_purchase_order_draft(**args)
    assert first["draft_id"] == second["draft_id"]
    assert len(store.drafts("a-1")) == 1


def test_approval_still_being_executed_elsewhere_is_not_resumed(client: TestClient) -> None:
    approval_id = _propose(client)["approvals"][0]["approval_id"]
    _crash_after_claim(client, approval_id, lease_left=timedelta(minutes=1))
    payload = {"decision": "approve", "reason": "ok", "decided_by": "Ops lead"}
    body = client.post(f"/api/v1/approvals/{approval_id}/decision", json=payload).json()
    # another caller holds the lease: it may still be running, so this one does nothing
    assert body["already_decided"] is True and body.get("resumed") is None
    assert body["approval"]["status"] == "approved"
    assert client.app.state.approvals.drafts(approval_id) == []  # type: ignore[attr-defined]


def test_a_caller_without_the_lease_cannot_record_the_result(client: TestClient) -> None:
    approval_id = _propose(client)["approvals"][0]["approval_id"]
    _crash_after_claim(client, approval_id)
    store = client.app.state.approvals  # type: ignore[attr-defined]
    now = datetime.now(UTC)
    assert store.claim_execution(
        approval_id, owner="taker", now=now, lease_until=now + timedelta(minutes=1)
    )
    failed = {"status": "error", "error_code": "TOOL_FAILED"}
    assert not store.finish(approval_id, status="failed", result=failed, now=now,
                            owner="crashed-process")
    assert store.finish(approval_id, status="executed", result={"status": "ok"}, now=now,
                        owner="taker")
    assert store.get(approval_id)["status"] == "executed"


def test_two_processes_resuming_one_approval_execute_it_once(settings: Settings) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    with (
        TestClient(create_app(settings), client=LOCAL_CLIENT) as first,
        TestClient(create_app(settings), client=LOCAL_CLIENT) as second,  # another process
    ):
        approval_id = _propose(first)["approvals"][0]["approval_id"]
        _crash_after_claim(first, approval_id)
        payload = {"decision": "approve", "reason": "ok", "decided_by": "Ops lead"}
        barrier = Barrier(2)

        def decide(client: TestClient) -> dict[str, Any]:
            barrier.wait()
            response = client.post(f"/api/v1/approvals/{approval_id}/decision", json=payload)
            assert response.status_code == 200, response.text
            return dict(response.json())

        with ThreadPoolExecutor(2) as pool:
            bodies = list(pool.map(decide, [first, second]))
        assert sum(1 for body in bodies if body.get("resumed")) == 1
        stored = first.get(f"/api/v1/approvals/{approval_id}").json()
        assert stored["status"] == "executed"
        assert len(stored["drafts"]) == 1


def test_draft_saves_from_two_processes_at_once_keep_one_draft(settings: Settings) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from db.approval_store import ApprovalStore
    from db.engine import create_schema, make_engine, sqlite_url

    engines = [make_engine(sqlite_url(settings.db_path)) for _ in range(2)]
    try:
        create_schema(engines[0])
        now = datetime.now(UTC)
        args = {"approval_id": "a-race", "supplier_number": SUPPLIER, "sku": SKU,
                "quantity": 1, "unit_cost": Decimal("1"), "estimated_amount": Decimal("1"),
                "order_date": now, "due_date": now, "priority": 0, "snapshot_id": "s"}
        barrier = Barrier(2)

        def save(engine: sa.Engine) -> str:
            barrier.wait()
            return str(ApprovalStore(engine).save_purchase_order_draft(**args)["draft_id"])

        with ThreadPoolExecutor(2) as pool:
            first, second = pool.map(save, engines)
        assert first == second
        assert len(ApprovalStore(engines[0]).drafts("a-race")) == 1
    finally:
        for engine in engines:
            engine.dispose()


def test_concurrent_decisions_in_one_process_both_see_the_finished_outcome(
    client: TestClient,
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    approval_id = _propose(client)["approvals"][0]["approval_id"]
    payload = {"decision": "approve", "reason": "ok", "decided_by": "Ops lead"}
    barrier = Barrier(2)

    def decide(_: int) -> dict[str, Any]:
        barrier.wait()
        return dict(
            client.post(f"/api/v1/approvals/{approval_id}/decision", json=payload).json()
        )

    with ThreadPoolExecutor(2) as pool:
        bodies = list(pool.map(decide, range(2)))
    # the second waits for the first: never a pending or half-done "approved" answer
    assert [b["approval"]["status"] for b in bodies] == ["executed", "executed"]
    assert sorted(b["already_decided"] for b in bodies) == [False, True]


def test_one_failing_resume_does_not_stop_the_others(client: TestClient) -> None:
    from api.approval_service import ApprovalService

    ids = [_propose(client)["approvals"][0]["approval_id"] for _ in range(2)]
    for approval_id in ids:
        _crash_after_claim(client, approval_id)
    real = client.app.state.runtime.executor  # type: ignore[attr-defined]

    class _FailsFirst:
        def __getattr__(self, name: str) -> Any:
            return getattr(real, name)

        def execute_approved(self, **kwargs: Any) -> Any:
            if kwargs["approval_id"] == ids[0]:
                raise RuntimeError("boom")
            return real.execute_approved(**kwargs)

    store = client.app.state.approvals  # type: ignore[attr-defined]
    service = ApprovalService(store, _FailsFirst(), lambda: _snapshot_id(client))  # type: ignore[arg-type]
    assert service.resume_interrupted() == [ids[1]]
    assert [store.get(i)["status"] for i in ids] == ["failed", "executed"]


def _snapshot_id(client: TestClient) -> str:
    return str(client.app.state.context.base_snapshot_id)  # type: ignore[attr-defined]


def test_startup_failing_part_way_still_releases_resources(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    import api.app as app_module
    import api.runtime as runtime_module

    closed: list[str] = []
    real_build = runtime_module.build_runtime

    def build(context: Any, **kwargs: Any) -> Any:
        runtime = real_build(context, **kwargs)
        real_close = runtime.close

        def close() -> None:
            closed.append("runtime")
            real_close()

        runtime.close = close
        return runtime

    def fail(app: Any) -> None:
        raise RuntimeError("resume failed")

    monkeypatch.setattr(runtime_module, "build_runtime", build)
    monkeypatch.setattr(app_module, "_resume_interrupted_approvals", fail)
    with pytest.raises(RuntimeError, match="resume failed"), TestClient(
        create_app(settings), client=LOCAL_CLIENT
    ):
        pass
    assert closed == ["runtime"]
