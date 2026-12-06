"""Stage 3 Output & Pre-Generation Evidence Guardrails."""

from __future__ import annotations

import math
import re
from decimal import Decimal, InvalidOperation
from typing import Any

# Match signed numbers or percentages while skipping ordinal list items (`1.`) & ISO dates.
_DATE_RE = re.compile(r"\b\d{4}-\d{1,2}-\d{1,2}\b|\b(?:19|20)\d{2}\b")
_LIST_PREFIX_RE = re.compile(r"(?m)^\s*\d+\.\s+")
_NUM_RE = re.compile(r"(?<![A-Za-z0-9_-])([+-]?\d[\d,]*(?:\.\d+)?)(%?)")
_EMBEDDED_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_MAX_LABEL_CHARS = 120


def verify_tool_evidence(
    tool_result: dict[str, Any],
    *,
    verifier: str | None,
) -> dict[str, str] | None:
    """Validate tool-returned structural invariants BEFORE the LLM generates its reply."""

    if verifier != "matched_simulation":
        return None
    if tool_result.get("status") != "ok":
        return {"name": "matched_simulation", "status": "not_evaluated"}

    data = tool_result.get("data")
    if not isinstance(data, dict):
        return {"name": "matched_simulation", "status": "blocked"}

    # Step 1: Verify Actual State remained untouched and matched run metadata is consistent.
    baseline_id = data.get("baseline_run_id")
    alternative_id = data.get("alternative_run_id")
    comparison = data.get("comparison")
    actual_unchanged = data.get("actual_state_unchanged") is True
    distinct_runs = bool(baseline_id and alternative_id and baseline_id != alternative_id)
    has_comparison = isinstance(comparison, dict) and len(comparison) > 0
    has_match_keys = bool(
        data.get("snapshot_hash")
        and data.get("horizon_days") is not None
        and data.get("random_seed") is not None
    )

    valid = actual_unchanged and distinct_runs and has_comparison and has_match_keys
    return {
        "name": "matched_simulation",
        "status": "passed" if valid else "blocked",
    }


def _collect_evidence_numbers(value: Any, out: list[Decimal]) -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, float) and not math.isfinite(value):
        return  # NaN breaks comparisons; infinity would make every number "within tolerance"
    if isinstance(value, (int, float)):
        out.append(Decimal(str(value)))
    elif isinstance(value, str):
        stripped = value.strip().replace(",", "").rstrip("%")
        if stripped and re.fullmatch(r"[+-]?\d+(?:\.\d+)?", stripped):
            try:
                out.append(Decimal(stripped))
            except InvalidOperation:
                pass
        elif len(value) <= _MAX_LABEL_CHARS:
            # Numbers inside short labels count too ("Water Bottle - 30 oz.", "Bin A12").
            # Long prose (playbooks, web snippets) does not, so it cannot vouch for any number.
            out.extend(Decimal(num) for num in _EMBEDDED_NUM_RE.findall(value))
    elif isinstance(value, dict):
        for child in value.values():
            _collect_evidence_numbers(child, out)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _collect_evidence_numbers(child, out)


def check_numerical_grounding(
    reply: str,
    evidence: list[dict[str, Any]],
) -> dict[str, Any]:
    """Audit whether key numbers in `reply` match tool evidence within tolerance."""

    ok_evidence = [item for item in evidence if item.get("status") == "ok"]
    if not ok_evidence or not reply.strip():
        return {"name": "numerical_grounding", "status": "not_evaluated"}

    # Step 1: Gather numeric values present in successful tool outputs (+ % scale for ratios).
    raw_nums: list[Decimal] = []
    for item in ok_evidence:
        _collect_evidence_numbers(item.get("data"), raw_nums)
    pct_nums = [num * Decimal("100") for num in raw_nums if abs(num) <= Decimal("1")]

    # Step 2: Extract candidate numbers from reply, ignoring markdown list prefixes and dates/years.
    cleaned = _LIST_PREFIX_RE.sub("", reply)
    cleaned = _DATE_RE.sub(" ", cleaned)
    ungrounded: list[str] = []

    for match in _NUM_RE.finditer(cleaned):
        raw_token = match.group(1).replace(",", "")
        is_percent = bool(match.group(2))
        try:
            candidate = Decimal(raw_token)
        except InvalidOperation:
            continue
        # Allow trivial small integers (0, 1, 2) often used in prose ("top 2 SKUs", "1 worker").
        if not is_percent and candidate in {Decimal("0"), Decimal("1"), Decimal("2")}:
            continue
        pool = (raw_nums + pct_nums) if is_percent else raw_nums
        matched = False
        for ref in pool:
            tolerance = max(Decimal("0.05"), abs(ref) * Decimal("0.01"))
            if abs(candidate - ref) <= tolerance:
                matched = True
                break
        if not matched:
            ungrounded.append(match.group(0))

    return {
        "name": "numerical_grounding",
        "status": "warning" if ungrounded else "passed",
        "ungrounded_numbers": ungrounded[:10],
    }


# Phrases that claim an action was carried out. Used only when the turn produced an approval
# request, where any such claim is false: nothing runs until a human approves it.
_COMPLETION_CLAIMS = (
    re.compile(
        r"\b(?:order|purchase order|PO|request|action)\b[^.\n]{0,40}?\b(?:has been|have been|"
        r"was|were|is now)\s+(?:placed|sent|issued|executed|completed|fulfilled|approved)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bI(?:'ve| have)?\s+(?:placed|sent|issued|executed|completed)\b[^.\n]{0,30}"
        r"\b(?:order|purchase order|PO)\b",
        re.IGNORECASE,
    ),
    re.compile(r"已(?:经)?(?:下单|完成采购|执行|发送给供应商|批准|生效)"),
)


def check_approval_honesty(reply: str, evidence: list[dict[str, Any]]) -> dict[str, Any] | None:
    """When the turn only *requested* approval, the reply must not say the action happened."""

    if not any(item.get("status") == "pending_approval" for item in evidence):
        return None
    claims = [m.group(0) for pattern in _COMPLETION_CLAIMS for m in pattern.finditer(reply)]
    return {
        "name": "approval_honesty",
        "status": "warning" if claims else "passed",
        "completion_claims": claims[:5],
    }


# Overall status is the most severe check: blocked > warning > passed > not_evaluated.
# "flagged" (indirect prompt injection seen in tool data) counts as a warning.
_SEVERITY = {"not_evaluated": 0, "passed": 1, "warning": 2, "flagged": 2, "blocked": 3}
_OVERALL = {0: "not_evaluated", 1: "passed", 2: "warning", 3: "blocked"}


def finalize_guardrails(
    *,
    prompt_security: dict[str, Any],
    pre_checks: list[dict[str, Any]],
    security_events: list[dict[str, Any]],
    reply: str,
    evidence: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate prompt security, pre-generation tool evidence checks, numerical grounding,
    and audit integrity into one status."""

    checks: list[dict[str, Any]] = []
    if prompt_security:
        checks.append(
            {
                "name": "prompt_injection",
                "status": "blocked" if prompt_security.get("status") == "blocked" else "passed",
            }
        )
    if any(event.get("type") == "indirect_prompt_injection" for event in security_events):
        checks.append({"name": "indirect_prompt_injection", "status": "flagged"})
    audit_failures = [e for e in security_events if e.get("type") == "audit_write_failed"]
    if audit_failures:
        checks.append(
            {
                "name": "audit_integrity",
                "status": "warning",
                "failed_tool_calls": [e.get("tool_call_id") for e in audit_failures][:10],
            }
        )
    checks.extend(pre_checks)

    grounding = check_numerical_grounding(reply, evidence)
    if grounding["status"] != "not_evaluated":
        checks.append(grounding)
    honesty = check_approval_honesty(reply, evidence)
    if honesty is not None:
        checks.append(honesty)

    severity = max((_SEVERITY.get(str(c.get("status")), 0) for c in checks), default=0)
    result: dict[str, Any] = {
        "schema_version": "agent-guardrails-v2",
        "status": _OVERALL[severity],
        "checks": checks,
    }
    if audit_failures:
        result["audit_integrity"] = "degraded"
    return result
