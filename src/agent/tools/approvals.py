"""Human-approval contract for ``act`` tools.

An ``act`` call from a model never runs its handler. The executor validates it like any
other call, then hands an ``ApprovalRequestDraft`` to the injected ``ApprovalSink`` and
returns ``status="pending_approval"``. Only ``ToolExecutor.execute_approved``, called by the
approval API after a human decision, runs the handler, and only if the stored arguments
still hash to the value recorded when the request was made.

This module defines the contract only; storage lives in ``db.approval_store``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from datetime import datetime, timedelta
from hashlib import sha256
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

from agent.tools.contracts import Channel

DEFAULT_APPROVAL_TTL = timedelta(hours=24)


def approval_ttl_from_env(env: Mapping[str, str] | None = None) -> timedelta:
    """``BC_APPROVAL_TTL_HOURS`` (default 24): how long a request may wait for a decision."""

    raw = (os.environ if env is None else env).get("BC_APPROVAL_TTL_HOURS", "").strip()
    hours = float(raw) if raw else DEFAULT_APPROVAL_TTL.total_seconds() / 3600
    if hours <= 0:
        raise ValueError("BC_APPROVAL_TTL_HOURS must be positive")
    return timedelta(hours=hours)


def canonical_json(value: Any) -> str:
    """Stable JSON: sorted keys, no whitespace, non-JSON values as strings."""

    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def arguments_hash(validated_arguments: dict[str, Any]) -> str:
    """sha256 of the canonical JSON of validated arguments; binds an approval to them."""

    return sha256(canonical_json(validated_arguments).encode("utf-8")).hexdigest()


class ApprovalRequestDraft(BaseModel):
    """Everything an approver needs, captured when the agent proposes the action."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    agent_run_id: str
    conversation_id: str
    channel: Channel
    tool_name: str
    arguments: dict[str, Any]
    arguments_hash: str
    snapshot_id: str
    summary: str = Field(max_length=500)
    risk_notes: list[str] = Field(default_factory=list)
    requested_at: datetime
    expires_at: datetime


class ApprovalSink(Protocol):
    """Where approval requests go. Implemented outside ``agent/`` (see db.approval_store)."""

    def create(self, draft: ApprovalRequestDraft) -> None: ...
