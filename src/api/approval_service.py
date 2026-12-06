"""Decide an approval request and, if approved, execute it through the ToolExecutor.

The ``approval_requests`` row is the source of truth: a decision is a conditional update on
it, so it holds across restarts and concurrent requests, and is made at most once.

    pending ──approve──► approved ──execute──► executed | failed
       │ ──reject───► rejected
       └──(deadline passed)──► expired

The decision is stored before the action runs, together with an execution lease: the caller
that approved holds it for ``EXECUTION_LEASE``. If the process stops in between, the request
stays ``approved`` with no result; once the lease has lapsed, it is resumed when the decision
is sent again and when the app starts (``resume_interrupted``). The lease lives in the
database, so callers in different processes never execute the same request at once, and only
the lease holder records the result. Running an approved action twice is still safe: its
handler is idempotent per approval (one purchase-order draft per approval ID).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from threading import Lock
from typing import Any, Literal
from uuid import uuid4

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


# How long an execution is presumed alive. Executing an approved action takes well under a
# second; a request still "approved" after this is taken to be interrupted and may be resumed.
EXECUTION_LEASE = timedelta(minutes=2)

logger = logging.getLogger("business_coordinator.approvals")

# Decisions on one approval in this process run one after another, so a concurrent repeat
# waits and returns the finished outcome rather than a half-done "approved" with no result.
# (Across processes the database lease keeps execution single; a repeat there may still see
# the request mid-execution.) Entries: approval ID -> [lock, callers using it].
_DECISION_LOCKS: dict[str, list[Any]] = {}
_DECISION_LOCKS_GUARD = Lock()


@contextmanager
def _one_decision_at_a_time(approval_id: str) -> Iterator[None]:
    with _DECISION_LOCKS_GUARD:
        entry = _DECISION_LOCKS.setdefault(approval_id, [Lock(), 0])
        entry[1] += 1
    try:
        with entry[0]:
            yield
    finally:
        with _DECISION_LOCKS_GUARD:
            entry[1] -= 1
            if entry[1] == 0:
                del _DECISION_LOCKS[approval_id]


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

        with _one_decision_at_a_time(approval_id):
            return self._decide(approval_id, decision, reason, decided_by)

    def _decide(
        self, approval_id: str, decision: Decision, reason: str, decided_by: str
    ) -> dict[str, Any]:
        owner = str(uuid4())  # this call, as the holder of the execution lease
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
            owner=owner,
            lease_until=now + EXECUTION_LEASE,
        )
        if not won:
            latest = self._get(approval_id)
            if latest["status"] == "pending":  # still pending, so the claim lost to the deadline
                self.store.expire(approval_id, now=now)
                latest = self._get(approval_id)
            if latest["status"] == "expired":
                raise ApprovalExpired(latest)
            if latest["status"] == "approved" and self._claim_execution(approval_id, owner):
                # Approved, but the action never finished (e.g. the process stopped): resume.
                resumed = self._run_claimed(latest, "approved", current_snapshot, outcome, owner)
                return {**resumed, "already_decided": True, "resumed": True}
            return outcome(True)

        return self._run_claimed(request, new_status, current_snapshot, outcome, owner)

    def _claim_execution(self, approval_id: str, owner: str) -> bool:
        now = self.clock()
        return self.store.claim_execution(
            approval_id, owner=owner, now=now, lease_until=now + EXECUTION_LEASE
        )

    def resume_interrupted(self) -> list[str]:
        """Finish every request approved but never executed whose lease has lapsed.

        Returns their IDs. A request another caller (in any process) is executing is skipped.
        """

        def outcome(already_decided: bool, **extra: Any) -> dict[str, Any]:
            return {"already_decided": already_decided, **extra}

        resumed = []
        for request in self.store.list_requests("approved", limit=1000):
            approval_id = str(request["approval_id"])
            owner = str(uuid4())
            if not self._claim_execution(approval_id, owner):
                continue
            current = self.current_snapshot_id()
            try:
                with _one_decision_at_a_time(approval_id):
                    self._run_claimed(request, "approved", current, outcome, owner)
            except Exception:  # recorded as failed by _run_claimed; go on with the others
                logger.exception("Resuming approval %s failed", approval_id)
                continue
            resumed.append(approval_id)
        return resumed

    def _run_claimed(
        self,
        request: dict[str, Any],
        new_status: Literal["approved", "rejected"],
        current_snapshot: str,
        outcome: Callable[..., dict[str, Any]],
        owner: str,
    ) -> dict[str, Any]:
        approval_id = str(request["approval_id"])
        try:
            return self._after_claim(
                request, approval_id, new_status, current_snapshot, outcome, owner
            )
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
                owner=owner,
            )
            raise

    def _after_claim(
        self,
        request: dict[str, Any],
        approval_id: str,
        new_status: Literal["approved", "rejected"],
        current_snapshot: str,
        outcome: Callable[..., dict[str, Any]],
        owner: str,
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
                owner=owner,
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
            owner=owner,
        )
        return outcome(False, execution=execution)
