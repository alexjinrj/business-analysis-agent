"""Human-approval API: list and inspect requests, decide them, export approved drafts.

``decided_by`` is self-reported: this app has no authentication, so it is stored as
``decided_by_claimed`` and shown as unverified (local demo). See docs/IDENTITY.md.
"""

from __future__ import annotations

from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field

from api.approval_service import ApprovalExpired, ApprovalNotFound, ApprovalService
from api.context import DemoContext
from api.security import authorize_local_or_token
from db.approval_store import ApprovalStore

approvals_router = APIRouter(prefix="/api/v1", tags=["approvals"])
ROUTERS = (approvals_router,)

ApprovalStatus = Literal["pending", "approved", "rejected", "expired", "executed", "failed"]
UNVERIFIED_NOTE = "decided_by is self-reported and not authenticated (local demo)."


class DecisionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["approve", "reject"]
    reason: str = Field(min_length=1, max_length=1000)
    decided_by: str = Field(
        min_length=1, max_length=120, description="Self-reported name; not authenticated."
    )


def _store(request: Request) -> ApprovalStore:
    store: ApprovalStore = request.app.state.approvals
    return store


def _with_links(approval: dict[str, Any]) -> dict[str, Any]:
    return {
        **approval,
        "agent_run_url": f"/api/assistant/runs/{approval['agent_run_id']}",
        "identity_note": UNVERIFIED_NOTE,
    }


@approvals_router.get("/approvals")
def list_approvals(
    request: Request, status: ApprovalStatus | None = None
) -> dict[str, Any]:
    items = _store(request).list_requests(status)
    return {"approvals": [_with_links(item) for item in items], "count": len(items)}


@approvals_router.get("/approvals/{approval_id}")
def get_approval(approval_id: UUID, request: Request) -> dict[str, Any]:
    store = _store(request)
    approval = store.get(str(approval_id))
    if approval is None:
        raise HTTPException(status_code=404, detail="Approval request not found")
    context: DemoContext = request.app.state.context
    return {
        **_with_links(approval),
        "current_snapshot_id": context.base_snapshot_id,
        "snapshot_changed": context.base_snapshot_id != approval["snapshot_id"],
        "drafts": store.drafts(str(approval_id)),
    }


@approvals_router.post("/approvals/{approval_id}/decision")
def decide_approval(
    approval_id: UUID,
    body: DecisionPayload,
    request: Request,
    x_upload_token: str | None = Header(default=None),
) -> dict[str, Any]:
    authorize_local_or_token(request, x_upload_token)
    context: DemoContext = request.app.state.context
    service = ApprovalService(
        _store(request), request.app.state.runtime.executor, lambda: context.base_snapshot_id
    )
    try:
        outcome = service.decide(
            str(approval_id),
            decision=body.decision,
            reason=body.reason,
            decided_by=body.decided_by,
        )
    except ApprovalNotFound as exc:
        raise HTTPException(status_code=404, detail="Approval request not found") from exc
    except ApprovalExpired as exc:
        raise HTTPException(
            status_code=409,
            detail={"message": "Approval request has expired", "approval": exc.approval},
        ) from exc
    outcome["approval"] = _with_links(outcome["approval"])
    return outcome


@approvals_router.get("/purchase-order-drafts")
def list_drafts(request: Request, approval_id: UUID | None = None) -> dict[str, Any]:
    drafts = _store(request).drafts(str(approval_id) if approval_id else None)
    return {"drafts": drafts, "count": len(drafts)}


@approvals_router.get("/purchase-order-drafts.csv", response_class=PlainTextResponse)
def export_drafts(request: Request, approval_id: UUID | None = None) -> PlainTextResponse:
    body = _store(request).drafts_csv(str(approval_id) if approval_id else None)
    return PlainTextResponse(
        body,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="purchase_order_drafts.csv"'},
    )
