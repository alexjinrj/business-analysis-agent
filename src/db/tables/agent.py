"""AI assistant history: one row per finished turn, one audit row per tool call."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import JSON, DateTime, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from db.tables.base import Base


class AgentRunRow(Base):
    __tablename__ = "agent_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(String(36), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)


class ToolCallAuditRow(Base):
    """One row per tool call. ``id`` is server-generated; ``tool_call_id`` comes from the
    model and may repeat across turns, so it is indexed but not unique."""

    __tablename__ = "tool_call_audit"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    tool_call_id: Mapped[str] = mapped_column(String(120), index=True)
    channel: Mapped[str | None] = mapped_column(String(10), nullable=True)  # NULL: legacy row
    conversation_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    agent_case_id: Mapped[str] = mapped_column(String(80))
    tool_name: Mapped[str] = mapped_column(String(80))
    argument_hash: Mapped[str] = mapped_column(String(64))
    result_reference: Mapped[str | None] = mapped_column(String(80), nullable=True)
    result_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(String(20))
    error_code: Mapped[str | None] = mapped_column(String(80), nullable=True)
    duration_ms: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    approval_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    # Tamper-evident chain (see db.audit_chain): row_hash = sha256(prev_hash + row content).
    seq: Mapped[int | None] = mapped_column(Integer, nullable=True, unique=True)
    prev_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    row_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
