"""Tamper-evident hash chain over ``tool_call_audit``.

Each row stores ``prev_hash`` (the previous row's ``row_hash``; 64 zeros for the first) and
``row_hash = sha256(prev_hash + canonical row content)``. ``seq`` orders the chain. Changing,
deleting or reordering any row breaks the chain at that row, and ``verify_chain`` reports it.

Limitation: deleting the newest rows leaves a valid shorter chain. Anchoring the latest hash
elsewhere (a log, a ticket) closes that gap; it is out of scope here.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from typing import Any

import sqlalchemy as sa
from sqlalchemy.engine import Connection

GENESIS_HASH = "0" * 64
CHAIN_FIELDS = (
    "id",
    "seq",
    "tool_call_id",
    "channel",
    "conversation_id",
    "agent_case_id",
    "tool_name",
    "argument_hash",
    "result_reference",
    "result_hash",
    "status",
    "error_code",
    "duration_ms",
    "created_at",
    "approval_id",
)


def storage_timestamp(value: Any) -> str:
    """One text form for a timestamp, however SQLite handed it back (str or datetime)."""

    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if not isinstance(value, datetime):
        raise TypeError(f"not a timestamp: {value!r}")
    if value.tzinfo is not None:
        value = value.astimezone(UTC).replace(tzinfo=None)
    return str(value.isoformat(sep=" ", timespec="microseconds"))


def row_content(values: Mapping[str, Any]) -> str:
    content = {name: values.get(name) for name in CHAIN_FIELDS}
    content["created_at"] = storage_timestamp(content["created_at"])
    return json.dumps(content, sort_keys=True, separators=(",", ":"), default=str)


def compute_row_hash(prev_hash: str, values: Mapping[str, Any]) -> str:
    return sha256((prev_hash + row_content(values)).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ChainReport:
    ok: bool
    rows_checked: int
    problem: str | None = None
    seq: int | None = None
    row_id: str | None = None

    def describe(self) -> str:
        if self.ok:
            return f"Audit chain OK: {self.rows_checked} rows verified."
        where = f" at seq={self.seq} id={self.row_id}" if self.row_id else ""
        return f"Audit chain BROKEN{where}: {self.problem} ({self.rows_checked} rows checked)."


def verify_chain(conn: Connection) -> ChainReport:
    rows = conn.execute(
        sa.text(f"SELECT {', '.join(CHAIN_FIELDS)}, prev_hash, row_hash FROM tool_call_audit")
    ).mappings()
    ordered: list[dict[str, Any]] = sorted(
        (dict(row) for row in rows), key=lambda r: (r["seq"] is None, r["seq"] or 0)
    )
    prev = GENESIS_HASH
    expected_seq = 1
    for checked, row in enumerate(ordered):
        problem: str | None = None
        if row["seq"] is None or row["row_hash"] is None:
            problem = "row is not part of the chain (no seq/row_hash)"
        elif row["seq"] != expected_seq:
            problem = f"expected seq {expected_seq}; rows are missing or reordered"
        elif row["prev_hash"] != prev:
            problem = "prev_hash does not match the previous row's row_hash"
        elif compute_row_hash(prev, row) != row["row_hash"]:
            problem = "row content does not match its row_hash (row was modified)"
        if problem is not None:
            return ChainReport(False, checked, problem, row["seq"], str(row["id"]))
        prev = str(row["row_hash"])
        expected_seq += 1
    return ChainReport(True, len(ordered))
