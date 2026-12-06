"""SQLite storage for approval requests and purchase-order drafts (side records only).

State changes are conditional UPDATEs (``... WHERE status = 'pending'``), so when two
decisions race exactly one wins and the other sees the stored outcome.
"""

from __future__ import annotations

import csv
import io
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Literal
from uuid import uuid4

from sqlalchemy import Engine, select, update
from sqlalchemy.orm import Session

from agent.tools.approvals import ApprovalRequestDraft
from db.tables.approvals import ApprovalRequestRow, PurchaseOrderDraftRow
from db.tables.base import from_storage_time, to_storage_time

# Same columns, in the same order, as the purchase_orders.csv import template.
PURCHASE_ORDER_CSV_COLUMNS = (
    "order_number",
    "supplier_number",
    "sku",
    "quantity",
    "unit_cost",
    "order_date",
    "due_date",
    "status",
    "priority",
    "data_origin",
    "source_record_id",
)


def _iso(value: datetime | None) -> str | None:
    return from_storage_time(value).isoformat() if value is not None else None


def _request_dict(row: ApprovalRequestRow) -> dict[str, Any]:
    return {
        "approval_id": row.id,
        "agent_run_id": row.agent_run_id,
        "conversation_id": row.conversation_id,
        "channel": row.channel,
        "tool_name": row.tool_name,
        "arguments": dict(row.arguments or {}),
        "arguments_hash": row.arguments_hash,
        "snapshot_id": row.snapshot_id,
        "summary": row.summary,
        "risk_notes": list(row.risk_notes or []),
        "status": row.status,
        "requested_at": _iso(row.requested_at),
        "expires_at": _iso(row.expires_at),
        "decided_at": _iso(row.decided_at),
        "decided_by_claimed": row.decided_by_claimed,
        "decided_by_verified": False,  # no authentication in this app
        "decision_reason": row.decision_reason,
        "executed_at": _iso(row.executed_at),
        "result": row.result,
    }


def _draft_dict(row: PurchaseOrderDraftRow) -> dict[str, Any]:
    return {
        "draft_id": row.id,
        "approval_id": row.approval_id,
        "order_number": row.order_number,
        "supplier_number": row.supplier_number,
        "sku": row.sku,
        "quantity": row.quantity,
        "unit_cost": str(row.unit_cost),
        "estimated_amount": str(row.estimated_amount),
        "order_date": _iso(row.order_date),
        "due_date": _iso(row.due_date),
        "priority": row.priority,
        "status": row.status,
        "snapshot_id": row.snapshot_id,
        "created_at": _iso(row.created_at),
    }


class ApprovalStore:
    """Approval requests (the source of truth for decisions) and the drafts they produce."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    # ---- ApprovalSink -----------------------------------------------------------------

    def create(self, draft: ApprovalRequestDraft) -> None:
        with Session(self.engine) as db, db.begin():
            db.add(
                ApprovalRequestRow(
                    id=draft.id,
                    agent_run_id=draft.agent_run_id,
                    conversation_id=draft.conversation_id,
                    channel=draft.channel,
                    tool_name=draft.tool_name,
                    arguments=draft.arguments,
                    arguments_hash=draft.arguments_hash,
                    snapshot_id=draft.snapshot_id,
                    summary=draft.summary,
                    risk_notes=list(draft.risk_notes),
                    status="pending",
                    requested_at=to_storage_time(draft.requested_at),
                    expires_at=to_storage_time(draft.expires_at),
                )
            )

    # ---- Reads ------------------------------------------------------------------------

    def get(self, approval_id: str) -> dict[str, Any] | None:
        with Session(self.engine) as db:
            row = db.get(ApprovalRequestRow, approval_id)
            return _request_dict(row) if row is not None else None

    def list_requests(
        self, status: str | None = None, *, limit: int = 100
    ) -> list[dict[str, Any]]:
        with Session(self.engine) as db:
            query = select(ApprovalRequestRow).order_by(ApprovalRequestRow.requested_at.desc())
            if status:
                query = query.where(ApprovalRequestRow.status == status)
            return [_request_dict(row) for row in db.scalars(query.limit(limit))]

    # ---- Conditional state changes ----------------------------------------------------

    def claim_decision(
        self,
        approval_id: str,
        *,
        decision: Literal["approved", "rejected"],
        reason: str,
        decided_by_claimed: str,
        now: datetime,
    ) -> bool:
        """pending → approved/rejected, only if still pending and not expired. True if won."""

        stored_now = to_storage_time(now)
        with Session(self.engine) as db, db.begin():
            outcome = db.execute(
                update(ApprovalRequestRow)
                .where(
                    ApprovalRequestRow.id == approval_id,
                    ApprovalRequestRow.status == "pending",
                    ApprovalRequestRow.expires_at > stored_now,
                )
                .values(
                    status=decision,
                    decided_at=stored_now,
                    decided_by_claimed=decided_by_claimed[:120],
                    decision_reason=reason,
                )
            )
            return bool(getattr(outcome, "rowcount", 0) == 1)

    def expire(self, approval_id: str, *, now: datetime) -> bool:
        """pending → expired, if its deadline has passed."""

        stored_now = to_storage_time(now)
        with Session(self.engine) as db, db.begin():
            outcome = db.execute(
                update(ApprovalRequestRow)
                .where(
                    ApprovalRequestRow.id == approval_id,
                    ApprovalRequestRow.status == "pending",
                    ApprovalRequestRow.expires_at <= stored_now,
                )
                .values(status="expired")
            )
            return bool(getattr(outcome, "rowcount", 0) == 1)

    def finish(
        self,
        approval_id: str,
        *,
        status: Literal["executed", "failed"],
        result: dict[str, Any],
        now: datetime,
    ) -> bool:
        """approved → executed/failed, recording the execution result."""

        with Session(self.engine) as db, db.begin():
            outcome = db.execute(
                update(ApprovalRequestRow)
                .where(
                    ApprovalRequestRow.id == approval_id,
                    ApprovalRequestRow.status == "approved",
                )
                .values(status=status, executed_at=to_storage_time(now), result=result)
            )
            return bool(getattr(outcome, "rowcount", 0) == 1)

    # ---- Purchase-order drafts ----------------------------------------------------------

    def save_purchase_order_draft(
        self,
        *,
        approval_id: str,
        supplier_number: str,
        sku: str,
        quantity: int,
        unit_cost: Decimal,
        estimated_amount: Decimal,
        order_date: datetime,
        due_date: datetime,
        priority: int,
        snapshot_id: str,
    ) -> dict[str, Any]:
        draft_id = str(uuid4())
        with Session(self.engine) as db, db.begin():
            existing = db.scalar(
                select(PurchaseOrderDraftRow).where(
                    PurchaseOrderDraftRow.approval_id == approval_id
                )
            )
            if existing is not None:  # a resumed execution: the draft is already there
                return _draft_dict(existing)
            row = PurchaseOrderDraftRow(
                id=draft_id,
                approval_id=approval_id,
                # The whole ID (32 hex digits; 38 characters fit String(40)): a prefix can collide.
                order_number=f"DRAFT-{approval_id.replace('-', '').upper()[:34]}",
                supplier_number=supplier_number,
                sku=sku,
                quantity=quantity,
                unit_cost=unit_cost,
                estimated_amount=estimated_amount,
                order_date=to_storage_time(order_date),
                due_date=to_storage_time(due_date),
                priority=priority,
                status="approved",
                snapshot_id=snapshot_id,
                created_at=to_storage_time(datetime.now(UTC)),
            )
            db.add(row)
            db.flush()
            return _draft_dict(row)

    def drafts(self, approval_id: str | None = None) -> list[dict[str, Any]]:
        with Session(self.engine) as db:
            query = select(PurchaseOrderDraftRow).order_by(PurchaseOrderDraftRow.created_at)
            if approval_id:
                query = query.where(PurchaseOrderDraftRow.approval_id == approval_id)
            return [_draft_dict(row) for row in db.scalars(query)]

    def drafts_csv(self, approval_id: str | None = None) -> str:
        """Drafts in the purchase_orders.csv import format.

        ``status`` is ``open`` (the import status for "to be placed"): an approved draft has
        not been sent to the supplier. ``source_record_id`` is the approval request ID.
        """

        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(PURCHASE_ORDER_CSV_COLUMNS)
        for draft in self.drafts(approval_id):
            writer.writerow(
                [
                    draft["order_number"],
                    draft["supplier_number"],
                    draft["sku"],
                    draft["quantity"],
                    draft["unit_cost"],
                    draft["order_date"],
                    draft["due_date"],
                    "open",
                    draft["priority"],
                    "derived",
                    draft["approval_id"],
                ]
            )
        return buffer.getvalue()
