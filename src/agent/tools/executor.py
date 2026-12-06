"""ToolExecutor: turn one LLM tool call into one audited ``RuntimeToolResult``.

Every failure becomes an error *result* (never an exception), so the model can read the
error code and fix its own arguments on the next round:

    INVALID_ARGUMENTS  bad JSON, schema violation, or a handler ``ValueError``
    UNKNOWN_TOOL       name not registered
    SKILL_NOT_ACTIVE   tool belongs to a skill the model has not activated yet
    ACCESS_DENIED      tool's access mode is not allowed for the agent
    SCOPE_REJECTED     arguments reference a snapshot/session outside this request
    TOOL_FAILED        unexpected handler crash (details hidden from the model)
    AUDIT_UNAVAILABLE  the audit row could not be written, so an ``act`` call was refused
    ARGUMENTS_MISMATCH approved arguments no longer hash to the value the approver saw

``act`` tools (``requires_approval=True``) never run from a model call: after the same
checks they become an approval request (``status="pending_approval"``). Their handler runs
only through ``execute_approved``, after a human decision.

Audit failures are handled by risk: ``read``/``simulate`` calls fail open (the result is
returned, marked ``audit_integrity="degraded"``), ``act`` calls fail closed (no effect).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Event
from time import perf_counter
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ValidationError

from agent.guardrails.input_guard import ALLOWED_AGENT_ACCESS
from agent.tools.approvals import (
    DEFAULT_APPROVAL_TTL,
    ApprovalRequestDraft,
    ApprovalSink,
    arguments_hash,
)
from agent.tools.contracts import RuntimeToolResult, ToolExecutionContext, ToolSpec
from agent.tools.registry import ToolRegistry

ScopeCheck = Callable[[dict[str, Any], str], None]
# (result, validated-or-raw arguments, execution context, duration in ms)
AuditSink = Callable[[RuntimeToolResult, dict[str, Any], ToolExecutionContext, int], None]
BatchItem = tuple[RuntimeToolResult, dict[str, Any], ToolSpec[Any] | None]

AUDIT_UNAVAILABLE = "AUDIT_UNAVAILABLE"
PENDING_APPROVAL_NOTE = (
    "Submitted for human approval. NOT executed: nothing has been ordered or sent. "
    "Tell the user it awaits approval; do not propose another action this turn."
)
_log = logging.getLogger("agent.audit")


class ToolRejected(Exception):
    """A call refused before or during execution, carrying the error code for the model."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _parse_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if not isinstance(raw, str):
        raise ToolRejected(
            "INVALID_ARGUMENTS", "Tool arguments must be a JSON object string or dict"
        )
    try:
        loaded = json.loads(raw or "{}")
    except ValueError as exc:
        raise ToolRejected("INVALID_ARGUMENTS", f"Malformed JSON arguments: {exc}") from exc
    if not isinstance(loaded, dict):
        raise ToolRejected(
            "INVALID_ARGUMENTS",
            "Malformed JSON arguments: Tool arguments JSON must decode to an object",
        )
    return loaded


def _validate(spec: ToolSpec[Any], args: dict[str, Any]) -> BaseModel:
    try:
        validated: BaseModel = spec.input_model.model_validate(args)
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(loc) for loc in err.get('loc', ()))}: {err.get('msg', 'invalid')}"
            for err in exc.errors()[:5]
        )
        raise ToolRejected("INVALID_ARGUMENTS", f"Invalid tool arguments: {details}") from exc
    return validated


def _unpack_call(call: dict[str, Any]) -> tuple[str, str, Any]:
    func = call.get("function") if isinstance(call, dict) else None
    func = func if isinstance(func, dict) else {}
    return str(call.get("id") or uuid4()), str(func.get("name") or ""), func.get("arguments")


def _reference_id(data: dict[str, Any], fallback: str) -> str:
    """The most specific ID in a result, used as the audit row's reference."""

    for key in ("alternative_run_id", "baseline_run_id", "simulation_run_id", "activated_skill"):
        value = data.get(key)
        if isinstance(value, str) and value:
            return value
    snapshot_id = data.get("snapshot_id")
    return snapshot_id if isinstance(snapshot_id, str) and snapshot_id else fallback


class ToolExecutor:
    """Execute tool calls with live context injection, parallel reads, and one audit row each."""

    def __init__(
        self,
        registry: ToolRegistry,
        scope_check: ScopeCheck,
        audit: AuditSink | None = None,
        *,
        approvals: ApprovalSink | None = None,
        approval_ttl: timedelta = DEFAULT_APPROVAL_TTL,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        max_workers: int = 4,
    ) -> None:
        self.registry = registry
        self.scope_check = scope_check
        self.audit = audit
        self.approvals = approvals
        self.approval_ttl = approval_ttl
        self.clock = clock
        self.max_workers = max(1, max_workers)

    def write_audit(
        self,
        result: RuntimeToolResult,
        args: dict[str, Any],
        ctx: ToolExecutionContext,
        elapsed_ms: int,
    ) -> bool:
        """Write one audit row. Returns False (and logs, without arguments) on failure."""

        if self.audit is None:
            return True
        try:
            self.audit(result, args, ctx, elapsed_ms)
        except Exception as exc:
            _log.error(
                "Audit write failed: tool=%s call_id=%s channel=%s error=%s",
                result.tool_name,
                result.tool_call_id,
                ctx.channel,
                type(exc).__name__,
            )
            return False
        return True

    def _authorize(self, name: str, active_skills: Sequence[str] | None) -> ToolSpec[Any]:
        spec = self.registry.get(name)
        if spec is None:
            raise ToolRejected("UNKNOWN_TOOL", f"Tool {name!r} is not registered.")
        if active_skills is not None:
            unlocked = {"core", *(skill for skill in active_skills if skill)}
            if not unlocked.intersection(spec.skill_tags):
                required = ", ".join(spec.skill_tags)
                raise ToolRejected(
                    "SKILL_NOT_ACTIVE",
                    f"Call activate_skill({required!r}) before calling {spec.name}.",
                )
        if spec.access not in ALLOWED_AGENT_ACCESS:
            raise ToolRejected("ACCESS_DENIED", "Tool access mode is not permitted.")
        return spec

    def execute_one(
        self,
        *,
        call_id: str,
        tool_name: str,
        raw_arguments: Any,
        ctx: ToolExecutionContext,
        active_skills: Sequence[str] | None = None,
        blocked_access: frozenset[str] = frozenset(),
    ) -> tuple[RuntimeToolResult, dict[str, Any]]:
        """Parse → authorize → validate → scope-check → run (or request approval) → audit."""

        started = perf_counter()
        spec = self.registry.get(tool_name)
        args: dict[str, Any] = {}

        def finish(**fields: Any) -> tuple[RuntimeToolResult, dict[str, Any]]:
            if spec is not None:
                fields.update(access=spec.access, state_type=spec.state_type)
            result = RuntimeToolResult(
                tool_call_id=call_id,
                tool_name=spec.name if spec else (tool_name or "unknown"),
                status="error" if "error_code" in fields else "ok",
                snapshot_id=ctx.snapshot_id,
                **fields,
            )
            elapsed_ms = int((perf_counter() - started) * 1000)
            if not self.write_audit(result, args, ctx, elapsed_ms):
                result.audit_integrity = "degraded"  # read/simulate: fail open, but say so
            return result, args

        try:
            args = _parse_arguments(raw_arguments)
            spec = self._authorize(tool_name, active_skills)
            if spec.access in blocked_access:
                raise ToolRejected(
                    "ACCESS_DENIED",
                    "An approval request is already pending in this turn; "
                    "answer the user instead of proposing another action.",
                )
            validated = _validate(spec, args)
            try:
                self.scope_check(args, ctx.snapshot_id)
            except ValueError as exc:
                raise ToolRejected("SCOPE_REJECTED", str(exc)) from exc
            if spec.requires_approval:
                return self._request_approval(spec, validated, call_id, ctx, started), args
            data = spec.handler(validated, ctx)
        except ToolRejected as exc:
            return finish(error_code=exc.code, error_message=exc.message[:300])
        except ValueError as exc:  # handler says the arguments make no sense for this data
            return finish(error_code="INVALID_ARGUMENTS", error_message=str(exc)[:300])
        except Exception:  # never leak SQL tracebacks or host paths to the model/browser
            return finish(error_code="TOOL_FAILED", error_message="Business tool execution failed.")
        return finish(data=data, reference_id=_reference_id(data, ctx.snapshot_id))

    def _request_approval(
        self,
        spec: ToolSpec[Any],
        validated: BaseModel,
        call_id: str,
        ctx: ToolExecutionContext,
        started: float,
    ) -> RuntimeToolResult:
        """Turn a validated act call into an approval request. The handler is NOT run.

        The audit row is written first and the request is created only if it succeeded
        (fail closed): no approval can exist without its proposal in the audit trail. If the
        request then cannot be saved, ``execute_one`` adds a TOOL_FAILED row for the same call.
        Raises ValueError (→ INVALID_ARGUMENTS) when the preview rejects the arguments.
        """

        if self.approvals is None or spec.preview is None:
            raise ToolRejected("ACCESS_DENIED", "Human approval is not available here.")
        preview = spec.preview(validated, ctx)
        resolved = preview.get("resolved_arguments")
        if isinstance(resolved, dict) and resolved:
            # Pin what the approver sees (e.g. a unit cost looked up from the snapshot): the
            # stored arguments and their hash must not leave it to be re-derived later.
            validated = _validate(spec, {**validated.model_dump(mode="json"), **resolved})
        stored_args = validated.model_dump(mode="json")
        now = self.clock()
        draft = ApprovalRequestDraft(
            id=str(uuid4()),
            agent_run_id=ctx.agent_run_id,
            conversation_id=ctx.conversation_id,
            channel=ctx.channel,
            tool_name=spec.name,
            arguments=stored_args,
            arguments_hash=arguments_hash(stored_args),
            snapshot_id=ctx.snapshot_id,
            summary=str(preview.get("summary") or spec.name)[:500],
            risk_notes=[str(note) for note in preview.get("risk_notes") or []],
            requested_at=now,
            expires_at=now + self.approval_ttl,
        )
        result = RuntimeToolResult(
            tool_call_id=call_id,
            tool_name=spec.name,
            status="pending_approval",
            access=spec.access,
            state_type=spec.state_type,
            snapshot_id=ctx.snapshot_id,
            reference_id=draft.id,
            approval_id=draft.id,
            data={
                "approval_id": draft.id,
                "approval_status": "pending",
                "summary": draft.summary,
                "risk_notes": draft.risk_notes,
                "arguments": stored_args,
                "arguments_hash": draft.arguments_hash,
                "expires_at": draft.expires_at.isoformat(),
                "executed": False,
                "note": PENDING_APPROVAL_NOTE,
            },
        )
        elapsed_ms = int((perf_counter() - started) * 1000)
        if not self.write_audit(result, stored_args, ctx, elapsed_ms):
            return RuntimeToolResult(
                tool_call_id=call_id,
                tool_name=spec.name,
                status="error",
                access=spec.access,
                state_type=spec.state_type,
                snapshot_id=ctx.snapshot_id,
                error_code=AUDIT_UNAVAILABLE,
                error_message="The audit log is unavailable, so no action was proposed.",
            )
        self.approvals.create(draft)  # if this raises, execute_one records TOOL_FAILED
        return result

    def record_decision(
        self,
        *,
        approval_id: str,
        tool_name: str,
        decision: Literal["approved", "rejected"],
        ctx: ToolExecutionContext,
    ) -> bool:
        """Audit a human decision on an approval request. False if the row was not written."""

        result = RuntimeToolResult(
            tool_call_id=f"approval:{approval_id}:decision",
            tool_name=tool_name,
            status=decision,
            access="act",
            snapshot_id=ctx.snapshot_id,
            reference_id=approval_id,
            approval_id=approval_id,
        )
        return self.write_audit(result, {"decision": decision}, ctx, 0)

    def execute_approved(
        self,
        *,
        approval_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        expected_hash: str,
        ctx: ToolExecutionContext,
    ) -> RuntimeToolResult:
        """The only way an act handler runs: after a human approved the request.

        Re-validates the stored arguments, checks they still hash to what the approver saw,
        re-runs the scope check and preview against ``ctx.snapshot_id`` (the snapshot current
        at execution time), then runs the handler and audits the execution.
        """

        started = perf_counter()
        spec = self.registry.get(tool_name)

        def finish(**fields: Any) -> RuntimeToolResult:
            result = RuntimeToolResult(
                tool_call_id=f"approval:{approval_id}:execute",
                tool_name=tool_name,
                status="error" if "error_code" in fields else "ok",
                access="act",
                state_type=spec.state_type if spec is not None else "actual",
                snapshot_id=ctx.snapshot_id,
                approval_id=approval_id,
                **fields,
            )
            elapsed_ms = int((perf_counter() - started) * 1000)
            if not self.write_audit(result, arguments, ctx, elapsed_ms):
                result.audit_integrity = "degraded"
            return result

        try:
            if spec is None or not spec.requires_approval:
                raise ToolRejected("UNKNOWN_TOOL", f"{tool_name!r} is not an approval tool.")
            validated = _validate(spec, arguments)
            if arguments_hash(validated.model_dump(mode="json")) != expected_hash:
                raise ToolRejected(
                    "ARGUMENTS_MISMATCH",
                    "Arguments changed after the request was made; nothing was executed.",
                )
            try:
                self.scope_check(arguments, ctx.snapshot_id)
            except ValueError as exc:
                raise ToolRejected("SCOPE_REJECTED", str(exc)) from exc
            if spec.preview is not None:
                spec.preview(validated, ctx)  # still valid against the current snapshot?
            data = spec.handler(validated, ctx.model_copy(update={"approval_id": approval_id}))
        except ToolRejected as exc:
            return finish(error_code=exc.code, error_message=exc.message[:300])
        except ValueError as exc:
            return finish(error_code="INVALID_ARGUMENTS", error_message=str(exc)[:300])
        except Exception:
            return finish(error_code="TOOL_FAILED", error_message="Approved action failed.")
        return finish(data=data, reference_id=approval_id)

    def execute_batch(
        self,
        calls: Sequence[dict[str, Any]],
        *,
        ctx: ToolExecutionContext,
        active_skills: Sequence[str] | None = None,
        cancel_event: Event | None = None,
        blocked_access: frozenset[str] = frozenset(),
    ) -> list[BatchItem]:
        """Run one round of calls in order. Pure-read batches fan out to a thread pool.

        Once a call in the batch produces ``pending_approval``, later ``act`` calls in the same
        batch are refused: one turn proposes at most one action.
        """

        requests = [_unpack_call(call) for call in calls]
        specs = [self.registry.get(name) for _, name, _ in requests]
        blocked = set(blocked_access)
        # Skills activated earlier in this batch unlock their tools for the later calls.
        skills = None if active_skills is None else list(active_skills)

        def run(request: tuple[str, str, Any]) -> tuple[RuntimeToolResult, dict[str, Any]]:
            call_id, name, raw_args = request
            return self.execute_one(
                call_id=call_id,
                tool_name=name,
                raw_arguments=raw_args,
                ctx=ctx,
                active_skills=skills,
                blocked_access=frozenset(blocked),
            )

        all_reads = all(
            spec is not None and spec.access == "read" and spec.name != "activate_skill"
            for spec in specs
        )
        if all_reads and len(requests) > 1:
            with ThreadPoolExecutor(max_workers=min(self.max_workers, len(requests))) as pool:
                outcomes = list(pool.map(run, requests))
        else:
            outcomes = []
            for request in requests:
                if cancel_event is not None and cancel_event.is_set():
                    break
                outcome = run(request)
                if outcome[0].status == "pending_approval":
                    blocked.add("act")
                activated = (outcome[0].data or {}).get("activated_skill")
                if skills is not None and outcome[0].status == "ok" and isinstance(activated, str):
                    skills.append(activated)
                outcomes.append(outcome)
        return [(result, args, spec) for (result, args), spec in zip(outcomes, specs, strict=False)]
