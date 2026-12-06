"""``propose_purchase_order``: the reference ``act`` tool (requires human approval).

From a model call it only produces an approval request (the executor runs ``preview``, never
the handler). After a human approves, the handler saves a purchase-order *draft* through the
injected ``save_draft``; the business tables are never written. The draft can be exported in
the ``purchase_orders.csv`` import format.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agent.tools.contracts import ToolExecutionContext, ToolSpec
from domain.snapshot.models import SnapshotLoader
from domain.snapshot.tables import build_tables

SaveDraft = Callable[..., dict[str, Any]]
_OPEN_PO_STATUSES = {"evaluating", "open", "ordered"}


@dataclass(frozen=True)
class PurchaseOrderLimits:
    """Bounds on one proposed purchase order. Defaults are placeholders for the user to set."""

    min_quantity: int = 1
    max_quantity: int = 5_000
    max_amount: Decimal = Decimal("50000")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> PurchaseOrderLimits:
        source = os.environ if env is None else env
        return cls(
            min_quantity=int(source.get("BC_PO_MIN_QUANTITY") or cls.min_quantity),
            max_quantity=int(source.get("BC_PO_MAX_QUANTITY") or cls.max_quantity),
            max_amount=Decimal(source.get("BC_PO_MAX_AMOUNT") or cls.max_amount),
        )


class ProposePurchaseOrderInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    supplier_number: str = Field(min_length=1, max_length=80, description="Supplier to order from.")
    sku: str = Field(min_length=1, max_length=80, description="Item SKU to replenish.")
    quantity: int = Field(ge=1, description="Units to order.")
    unit_cost: Decimal | None = Field(
        default=None,
        gt=0,
        max_digits=14,
        decimal_places=4,
        description="Omit to use the last purchase price for this SKU (else standard cost).",
    )
    due_in_days: int = Field(default=14, ge=1, le=120, description="Requested delivery lead time.")
    reason: str = Field(
        min_length=1, max_length=300, description="Why this order is needed (shown to approver)."
    )


# Explicit quantities in the user's own words: "40 units", "120 pcs", "10 of", "quantity 50",
# "40 件", "订 50". Numbers inside codes (WB-H098) and measures ("30 oz") do not count.
_QUANTITY_PATTERNS = (
    re.compile(
        r"(?<![\w.,-])(\d[\d,]*)\s*(?:units?|pcs|pieces|items|of\b|"
        r"件|个|台|张|套|箱|只|把|支|瓶|盒|条|份)",
        re.IGNORECASE,
    ),
    re.compile(r"(?:quantity|qty|数量)\s*(?:of|is|为|是|[:：=])?\s*(\d[\d,]*)", re.IGNORECASE),
    re.compile(r"(?:订购?|采购|下单|补货?|买|进货?)\s*(\d[\d,]*)"),
)
_DO_NOT_SUBSTITUTE = (
    "Do not pick a different quantity yourself: tell the user and ask how many to order."
)


def requested_quantities(text: str | None) -> set[int]:
    """Quantities the user stated explicitly; empty when they left the quantity open."""

    found: set[int] = set()
    for pattern in _QUANTITY_PATTERNS:
        for match in pattern.finditer(text or ""):
            digits = match.group(1).replace(",", "")
            if digits.isdigit():
                found.add(int(digits))
    return found


@dataclass(frozen=True)
class _Plan:
    supplier_number: str
    supplier_name: str
    sku: str
    item_name: str
    quantity: int
    unit_cost: Decimal
    amount: Decimal
    risk_notes: list[str]


def make_purchase_order_tools(
    load_snapshot: SnapshotLoader,
    save_draft: SaveDraft,
    limits: PurchaseOrderLimits | None = None,
) -> tuple[ToolSpec[Any], ...]:
    bounds = limits or PurchaseOrderLimits()

    def plan(inp: ProposePurchaseOrderInput, ctx: ToolExecutionContext) -> _Plan:
        """Check the order against the snapshot and the limits; ValueError if it is invalid."""

        tables = build_tables(load_snapshot(ctx.snapshot_id))
        item = next((r for r in tables["items"] if r["sku"] == inp.sku), None)
        if item is None:
            raise ValueError(f"SKU {inp.sku!r} does not exist in the current snapshot.")
        supplier = next(
            (r for r in tables["suppliers"] if r["supplier_number"] == inp.supplier_number), None
        )
        if supplier is None:
            raise ValueError(
                f"Supplier {inp.supplier_number!r} does not exist in the current snapshot."
            )
        asked = requested_quantities(ctx.user_request)
        if asked and inp.quantity not in asked:
            raise ValueError(
                f"The user asked for {', '.join(map(str, sorted(asked)))} units, not "
                f"{inp.quantity}. Propose exactly the quantity the user stated. "
                f"{_DO_NOT_SUBSTITUTE}"
            )
        if not bounds.min_quantity <= inp.quantity <= bounds.max_quantity:
            raise ValueError(
                f"Quantity must be between {bounds.min_quantity} and {bounds.max_quantity}; "
                f"no request was filed. {_DO_NOT_SUBSTITUTE}"
            )

        history = [r for r in tables["purchase_orders"] if r["sku"] == inp.sku]
        same_supplier = [r for r in history if r["supplier_number"] == inp.supplier_number]
        last = max(same_supplier or history, key=lambda r: r["order_date"], default=None)
        reference_cost = (
            Decimal(last["unit_cost"]) if last else Decimal(item["standard_cost"])
        ).quantize(Decimal("0.0001"))
        unit_cost = inp.unit_cost if inp.unit_cost is not None else reference_cost
        if unit_cost <= 0:
            raise ValueError("No usable unit cost for this SKU; pass unit_cost explicitly.")
        amount = (unit_cost * inp.quantity).quantize(Decimal("0.01"))
        if amount > bounds.max_amount:
            raise ValueError(
                f"Estimated amount {amount} exceeds the per-order limit of {bounds.max_amount}; "
                f"no request was filed. {_DO_NOT_SUBSTITUTE}"
            )

        notes: list[str] = []
        if not supplier["active"]:
            notes.append("Supplier is marked inactive.")
        if not item["active"]:
            notes.append("Item is marked inactive.")
        if not same_supplier:
            notes.append("No purchase history with this supplier for this SKU.")
        if reference_cost > 0 and abs(unit_cost - reference_cost) / reference_cost > Decimal("0.2"):
            notes.append(f"Unit cost differs by more than 20% from the reference {reference_cost}.")
        open_qty = sum(
            Decimal(r["quantity"]) for r in history if r["status"] in _OPEN_PO_STATUSES
        )
        if open_qty > 0:
            notes.append(f"{open_qty} units of this SKU are already on open purchase orders.")
        on_hand = sum(Decimal(r["quantity"]) for r in tables["inventory"] if r["sku"] == inp.sku)
        if on_hand + open_qty > Decimal(item["reorder_point"]) * 3:
            notes.append(
                f"On hand ({on_hand}) plus open orders already exceed 3x the reorder point."
            )
        if amount > bounds.max_amount / 2:
            notes.append("Amount is above half of the per-order limit.")
        return _Plan(
            supplier_number=inp.supplier_number,
            supplier_name=str(supplier["name"]),
            sku=inp.sku,
            item_name=str(item["name"]),
            quantity=inp.quantity,
            unit_cost=unit_cost,
            amount=amount,
            risk_notes=notes,
        )

    def preview(inp: ProposePurchaseOrderInput, ctx: ToolExecutionContext) -> dict[str, Any]:
        p = plan(inp, ctx)
        return {
            "summary": (
                f"Purchase {p.quantity} x {p.sku} ({p.item_name}) from {p.supplier_name} "
                f"({p.supplier_number}) at {p.unit_cost} each, estimated {p.amount}. "
                f"Reason: {inp.reason}"
            ),
            "risk_notes": p.risk_notes,
            # The approver approves this price: store it, so a later import cannot change it.
            "resolved_arguments": {"unit_cost": str(p.unit_cost)},
        }

    def execute(inp: ProposePurchaseOrderInput, ctx: ToolExecutionContext) -> dict[str, Any]:
        if not ctx.approval_id:
            raise ValueError("propose_purchase_order runs only after human approval.")
        p = plan(inp, ctx)
        now = datetime.now(UTC)
        draft = save_draft(
            approval_id=ctx.approval_id,
            supplier_number=p.supplier_number,
            sku=p.sku,
            quantity=p.quantity,
            unit_cost=p.unit_cost,
            estimated_amount=p.amount,
            order_date=now,
            due_date=now + timedelta(days=inp.due_in_days),
            priority=0,
            snapshot_id=ctx.snapshot_id,
        )
        return {
            "approval_id": ctx.approval_id,
            "purchase_order_draft": draft,
            "business_tables_changed": False,
            "note": "Draft saved for export; it has not been sent to the supplier.",
        }

    spec = ToolSpec(
        name="propose_purchase_order",
        description=(
            "Propose a replenishment purchase order (supplier, SKU, quantity) for HUMAN "
            "APPROVAL. Nothing is ordered: the call only creates an approval request and returns "
            "status 'pending_approval'. Use after diagnose_bottleneck or inventory data show a "
            "stock shortage. Propose at most one order per turn, then tell the user it awaits "
            "approval. Quantity: use exactly the number the user asked for; choose one only if "
            "the user did not give one, and say why. If the call is rejected (limits, unknown "
            "SKU), report that to the user instead of retrying with other values."
        ),
        input_model=ProposePurchaseOrderInput,
        access="act",
        handler=execute,
        skill_tags=("core",),
        state_type="actual",
        requires_approval=True,
        preview=preview,
    )
    return (spec,)
