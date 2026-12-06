"""Decide an approval request and, if approved, execute it through the ToolExecutor.

The ``approval_requests`` row is the source of truth: a decision is a conditional update on
it, so it holds across restarts and concurrent requests, and is made at most once.

    pending ──approve──► approved ──execute──► executed | failed
       │ ──reject───► rejected
       └──(deadline passed)──► expired
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Literal

from agent.tools.contracts import ToolExecutionContext
from agent.tools.executor import AUDIT_UNAVAILABLE, ToolExecutor
from db.approval_store import ApprovalStore

Decision = Literal["approve", "reject"]


class ApprovalNotFound(LookupError):
    pass


class ApprovalExpired(Exception):
    def __init__(self, approval: dict[str, Any]) -> None:
        super().__init__("Approval request has expired")
        self.approval = approval


class ApprovalService:
    def __init__(
        self,
        store: ApprovalStore,
        executor: ToolExecutor,
        current_snapshot_id: Callable[[], str],
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.store = store
        self.executor = executor
        self.current_snapshot_id = current_snapshot_id
        self.clock = clock

    def _get(self, approval_id: str) -> dict[str, Any]:
        request = self.store.get(approval_id)
        if request is None:
            raise ApprovalNotFound(approval_id)
        return request

    def decide(
        self, approval_id: str, *, decision: Decision, reason: str, decided_by: str
    ) -> dict[str, Any]:
        """Record one decision. Repeats return the stored outcome without re-executing."""

        request = self._get(approval_id)
        current_snapshot = self.current_snapshot_id()
        snapshot_changed = current_snapshot != request["snapshot_id"]
        now = self.clock()
        new_status: Literal["approved", "rejected"] = (
            "approved" if decision == "approve" else "rejected"
        )

        def outcome(already_decided: bool, **extra: Any) -> dict[str, Any]:
            return {
                "approval": self._get(approval_id),
                "already_decided": already_decided,
                "snapshot_changed": snapshot_changed,
                "execution": None,
                **extra,
            }

        won = request["status"] == "pending" and self.store.claim_decision(
            approval_id,
            decision=new_status,
            reason=reason,
            decided_by_claimed=decided_by,
            now=now,
        )
        if not won:
            latest = self._get(approval_id)
            if latest["status"] == "pending":  # still pending, so the claim lost to the deadline
                self.store.expire(approval_id, now=now)
                latest = self._get(approval_id)
            if latest["status"] == "expired":
                raise ApprovalExpired(latest)
            return outcome(True)

        try:
            return self._after_claim(request, approval_id, new_status, current_snapshot, outcome)
        except Exception:
            # The claim is already stored. Never leave the request stuck in "approved" with no
            # result: record the failure, so a retry reports it instead of silently nothing.
            self.store.finish(
                approval_id,
                status="failed",
                result={
                    "status": "error",
                    "error_code": "TOOL_FAILED",
                    "error_message": "The decision could not be completed.",
                },
                now=self.clock(),
            )
            raise

    def _after_claim(
        self,
        request: dict[str, Any],
        approval_id: str,
        new_status: Literal["approved", "rejected"],
        current_snapshot: str,
        outcome: Callable[..., dict[str, Any]],
    ) -> dict[str, Any]:
        decision_ctx = ToolExecutionContext(
            snapshot_id=request["snapshot_id"],
            agent_run_id=request["agent_run_id"],
            conversation_id=request["conversation_id"],
            channel=request["channel"],
        )
        audited = self.executor.record_decision(
            approval_id=approval_id,
            tool_name=request["tool_name"],
            decision=new_status,
            ctx=decision_ctx,
        )
        if new_status == "rejected":
            return outcome(False, audit_integrity=None if audited else "degraded")
        if not audited:  # act: fail closed, never execute without the decision on record
            self.store.finish(
                approval_id,
                status="failed",
                result={
                    "status": "error",
                    "error_code": AUDIT_UNAVAILABLE,
                    "error_message": "The audit log is unavailable; nothing was executed.",
                },
                now=self.clock(),
            )
            return outcome(False)

        result = self.executor.execute_approved(
            approval_id=approval_id,
            tool_name=request["tool_name"],
            arguments=request["arguments"],
            expected_hash=request["arguments_hash"],
            ctx=decision_ctx.model_copy(update={"snapshot_id": current_snapshot}),
        )
        execution = result.model_dump(mode="json", exclude_none=True)
        self.store.finish(
            approval_id,
            status="executed" if result.status == "ok" else "failed",
            result=execution,
            now=self.clock(),
        )
        return outcome(False, execution=execution)
