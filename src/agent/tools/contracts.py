"""Unified declarative tool contracts (`ToolSpec`, `ToolExecutionContext`, `RuntimeToolResult`)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

# act = an effect outside the agent (e.g. a purchase-order draft). act tools always require
# human approval: the executor never runs their handler from a model call (see approvals.py).
AccessMode = Literal["read", "simulate", "act"]
# external = public web content (web_search): never company state.
StateScope = Literal["actual", "simulated", "control", "external"]
# Which entry point started the call; recorded on every audit row.
Channel = Literal["web", "api", "mcp", "eval"]


class ToolExecutionContext(BaseModel):
    """Per-call dynamic execution context injected into every tool handler."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    snapshot_id: str
    agent_run_id: str
    conversation_id: str
    channel: Channel = "api"
    # Set only when an approved act call is executed (ToolExecutor.execute_approved).
    approval_id: str | None = None
    # The user's message for this turn, when a person asked (web/api chat). act-tool previews
    # use it to check the call matches what was asked. Never written to the audit log.
    user_request: str | None = None


class RuntimeToolResult(BaseModel):
    """Framework-neutral result envelope returned by every runtime tool execution."""

    model_config = ConfigDict(extra="forbid")

    tool_call_id: str
    tool_name: str
    # pending_approval: an act call became an approval request; nothing was executed.
    # approved / rejected: audit-only rows recording a human decision on such a request.
    status: Literal["ok", "error", "pending_approval", "approved", "rejected"]
    access: AccessMode = "read"
    state_type: StateScope = "actual"
    snapshot_id: str | None = None
    reference_id: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)
    error_code: str | None = None
    error_message: str | None = None
    approval_id: str | None = None
    # Set to "degraded" only when the audit row for this call could not be written.
    # Bookkeeping for the runtime; the graph strips it before the model sees the result.
    audit_integrity: Literal["degraded"] | None = None


@dataclass(frozen=True)
class ToolSpec[InT: BaseModel]:
    """Declarative strongly-typed specification for one Agent capability."""

    name: str
    description: str
    input_model: type[InT]
    access: AccessMode
    handler: Callable[[InT, ToolExecutionContext], dict[str, Any]]
    skill_tags: tuple[str, ...] = ("core",)
    verifier: str | None = None
    state_type: StateScope = "actual"
    requires_approval: bool = False
    # act tools only: check the call against the current snapshot and describe it for the
    # approver. Returns {"summary": str, "risk_notes": list[str]}; ValueError rejects the call.
    preview: Callable[[InT, ToolExecutionContext], dict[str, Any]] | None = None

    @property
    def input_schema(self) -> dict[str, Any]:
        schema = self.input_model.model_json_schema()
        schema.pop("title", None)
        return dict(schema)

    def public_definition(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
            "access": self.access,
            "skill_tags": list(self.skill_tags),
            "verifier": self.verifier,
            "state_type": self.state_type,
            "requires_approval": self.requires_approval,
        }

    def openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_schema,
            },
        }
