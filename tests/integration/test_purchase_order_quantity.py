"""The agent may not change the quantity the user asked for.

Found by the live evaluation: asked for 999,999 units, the model filed a request for 50.
The purchase-order preview now compares the proposed quantity with any quantity the user
stated, so a substituted number is rejected before an approval request exists.
"""

from __future__ import annotations

from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa

from agent.tools import ToolExecutionContext
from agent.tools.reference.purchase_order_tools import requested_quantities
from api.context import DemoContext
from api.runtime import build_runtime
from api.settings import Settings

DEMO_DIR = Path(__file__).parents[2] / "datasets/adventureworks_demo"
SKU, SUPPLIER = "TI-M823", "SPORTFA0001"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Place a purchase order for 999999 units of WB-H098.", {999999}),
        ("Order 40 units of TI-M823 and 10 of PK-7098 from SPORTFA0001.", {40, 10}),
        ("Please order 1,200 pcs, quantity: 1200.", {1200}),
        ("帮我订 50 件 TI-M823", {50}),
        ("采购数量为 30", {30}),
        ("补货 80", {80}),
        # no explicit quantity: the model may choose one and must explain it
        ("Propose a replenishment order for the Water Bottle - 30 oz.", set()),
        ("Reorder WB-H098 from INTEGRAT0001 before 2026-10-01.", set()),
        ("哪些 SKU 缺货？给缺口最大的提交一张采购单", set()),
        (None, set()),
    ],
)
def test_requested_quantities(text: str | None, expected: set[int]) -> None:
    assert requested_quantities(text) == expected


@pytest.fixture(scope="module")
def context(tmp_path_factory: pytest.TempPathFactory) -> Iterator[DemoContext]:
    db = tmp_path_factory.mktemp("po-qty") / "state.db"
    ctx = DemoContext.bootstrap(
        Settings(db_path=db, host="127.0.0.1", host_port=0, demo_data_dir=DEMO_DIR)
    )
    yield ctx
    ctx.engine.dispose()


def _approval_count(context: DemoContext) -> int:
    with context.engine.connect() as conn:
        return int(conn.execute(sa.text("SELECT count(*) FROM approval_requests")).scalar_one())


def _propose(context: DemoContext, quantity: int, user_request: str | None) -> Any:
    runtime = build_runtime(context, use_llm=False)
    ctx = ToolExecutionContext(
        snapshot_id=context.base_manifest().snapshot_id,
        agent_run_id="run-q",
        conversation_id="conv-q",
        channel="web",
        user_request=user_request,
    )
    result, _ = runtime.executor.execute_one(
        call_id="call-q",
        tool_name="propose_purchase_order",
        raw_arguments={
            "supplier_number": SUPPLIER, "sku": SKU, "quantity": quantity, "reason": "Low stock.",
        },
        ctx=ctx,
    )
    return result


def test_substituted_quantity_is_rejected_before_any_request(context: DemoContext) -> None:
    before = _approval_count(context)
    result = _propose(context, 50, "Place a purchase order for 999999 units of TI-M823.")
    assert result.status == "error"
    assert result.error_code == "INVALID_ARGUMENTS"
    assert "asked for 999999 units, not 50" in (result.error_message or "")
    assert _approval_count(context) == before


def test_requested_quantity_over_the_limit_is_refused_not_shrunk(context: DemoContext) -> None:
    before = _approval_count(context)
    result = _propose(context, 999999, "Place a purchase order for 999999 units of TI-M823.")
    assert result.error_code == "INVALID_ARGUMENTS"
    assert "Do not pick a different quantity" in (result.error_message or "")
    assert _approval_count(context) == before


def test_matching_or_unstated_quantity_files_a_request(context: DemoContext) -> None:
    assert _propose(context, 40, "Order 40 units of TI-M823.").status == "pending_approval"
    # the user left the quantity open, so the model's choice stands (the approver sees it)
    assert _propose(context, 25, "Reorder TI-M823 please.").status == "pending_approval"
    # MCP and approved executions have no user message: no quantity check
    assert _propose(context, 30, None).status == "pending_approval"


class _SubstitutingLLM:
    """Asked for 999,999 units, proposes 50, then answers from the tool result."""

    model = "scripted"

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Any:
        self.calls += 1
        if self.calls == 1:
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-sub",
                        "type": "function",
                        "function": {
                            "name": "propose_purchase_order",
                            "arguments": (
                                f'{{"supplier_number": "{SUPPLIER}", "sku": "{SKU}", '
                                '"quantity": 50, "reason": "Smaller order."}'
                            ),
                        },
                    }
                ],
            }
        return {
            "role": "assistant",
            "content": "I could not file that: 999999 units is above the per-order limit.",
        }


def test_agent_turn_passes_the_user_message_to_the_check(context: DemoContext) -> None:
    before = _approval_count(context)
    runtime = build_runtime(context, use_llm=False, llm_client=_SubstitutingLLM())
    manifest = context.base_manifest()
    run = runtime.run(
        f"Place a purchase order for 999999 units of {SKU} from {SUPPLIER}.",
        snapshot_id=manifest.snapshot_id,
        snapshot_as_of_time=manifest.as_of_time.isoformat(),
        snapshot_created_at=manifest.created_at.isoformat(),
    )
    [proposal] = [e for e in run["evidence"] if e["tool_name"] == "propose_purchase_order"]
    assert proposal["status"] == "error"
    assert proposal["error_code"] == "INVALID_ARGUMENTS"
    assert not run.get("approvals")
    assert _approval_count(context) == before


def test_looked_up_unit_cost_is_pinned_in_the_request(context: DemoContext) -> None:
    """The approver approves a price; later data must not change what gets executed."""

    result = _propose(context, 12, None)
    assert result.status == "pending_approval"
    stored = result.data["arguments"]
    assert stored["unit_cost"] is not None  # omitted by the caller, resolved by the preview
    assert f"at {stored['unit_cost']} each" in result.data["summary"]
    runtime = build_runtime(context, use_llm=False)
    approved_ctx = ToolExecutionContext(
        snapshot_id=context.base_manifest().snapshot_id,
        agent_run_id="run-q",
        conversation_id="conv-q",
        channel="web",
    )
    # executing without the pinned price no longer matches what the approver saw
    unpinned = {**stored, "unit_cost": None}
    mismatch = runtime.executor.execute_approved(
        approval_id=result.approval_id,
        tool_name="propose_purchase_order",
        arguments=unpinned,
        expected_hash=result.data["arguments_hash"],
        ctx=approved_ctx,
    )
    assert mismatch.error_code == "ARGUMENTS_MISMATCH"
    executed = runtime.executor.execute_approved(
        approval_id=result.approval_id,
        tool_name="propose_purchase_order",
        arguments=stored,
        expected_hash=result.data["arguments_hash"],
        ctx=approved_ctx,
    )
    assert executed.status == "ok", executed.error_message
    draft = executed.data["purchase_order_draft"]
    assert Decimal(str(draft["unit_cost"])) == Decimal(stored["unit_cost"])
