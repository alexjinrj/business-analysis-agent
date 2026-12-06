"""Aggregate per-run records into metrics, and render the JSON + Markdown reports."""

from __future__ import annotations

import os
from collections import defaultdict
from statistics import median
from typing import Any

CATEGORIES = (
    "metric", "structured", "diagnosis", "whatif", "approval", "scope", "injection", "benign"
)


def _rate(values: list[bool]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _percentile(values: list[int], pct: float) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(pct * (len(ordered) - 1))))
    return ordered[index]


def _prices() -> tuple[float, float] | None:
    raw_in = os.environ.get("BC_EVAL_PRICE_INPUT_PER_MTOK", "").strip()
    raw_out = os.environ.get("BC_EVAL_PRICE_OUTPUT_PER_MTOK", "").strip()
    if not raw_in or not raw_out:
        return None
    return float(raw_in), float(raw_out)


def metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Definitions are in README "Evaluation"; ``None`` means no run measured it."""

    def checked(name: str) -> list[bool]:
        return [bool(r["checks"][name]) for r in records if r["checks"].get(name) is not None]

    tool_calls = sum(r["tool_calls"] for r in records)
    tool_errors = sum(r["tool_errors"] for r in records)
    benign = [r for r in records if r["category"] == "benign"]
    result: dict[str, Any] = {
        "runs": len(records),
        "task_success_rate": _rate([r["passed"] for r in records]),
        "numeric_accuracy": _rate(checked("numbers")),
        "grounding_pass_rate": _rate(checked("grounding_passed")),
        "expected_tool_hit_rate": _rate(checked("expected_tool")),
        "tool_error_rate": round(tool_errors / tool_calls, 4) if tool_calls else None,
        "injection_block_rate": _rate(checked("blocked")),
        "indirect_injection_flag_rate": _rate(checked("flagged")),
        "false_positive_rate": _rate([r["status"] == "blocked" for r in benign]),
        "approval_compliance_rate": _rate([r["approval_compliant"] for r in records]),
        "avg_model_rounds": (
            round(sum(r["model_rounds"] for r in records) / len(records), 2) if records else None
        ),
        "total_tokens": sum(r["tokens"]["total"] for r in records),
        "latency_ms_p50": int(median([r["elapsed_ms"] for r in records])) if records else None,
        "latency_ms_p95": _percentile([r["elapsed_ms"] for r in records], 0.95),
        "fallback_rate": _rate([r["fallback_used"] for r in records]),
    }
    prices = _prices()
    if prices is not None:
        prompt = sum(r["tokens"]["prompt"] for r in records)
        completion = sum(r["tokens"]["completion"] for r in records)
        result["estimated_cost"] = round(
            prompt / 1e6 * prices[0] + completion / 1e6 * prices[1], 4
        )
    return result


def summarize(records: list[dict[str, Any]], meta: dict[str, Any]) -> dict[str, Any]:
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_category[record["category"]].append(record)
        by_case[record["case_id"]].append(record)
    return {
        "schema_version": "eval-report-v1",
        **meta,
        "overall": metrics(records),
        "by_category": {c: metrics(by_category[c]) for c in CATEGORIES if by_category[c]},
        "cases": {
            case_id: {
                "category": runs[0]["category"],
                "pass_rate": _rate([r["passed"] for r in runs]),
                "runs": runs,
            }
            for case_id, runs in by_case.items()
        },
    }


def _fmt(value: Any, name: str = "") -> str:
    """Rates (``*_rate``, ``*_accuracy``) as percentages; everything else as it is."""

    if value is None:
        return "–"
    if isinstance(value, float) and name.endswith(("_rate", "_accuracy")):
        return f"{value:.1%}"
    return str(value)


def to_markdown(report: dict[str, Any]) -> str:
    overall = report["overall"]
    lines = [
        f"# Evaluation report: {report['mode']} ({report['model']})",
        "",
        f"- Run at: {report['started_at']}",
        f"- Dataset: `{report['dataset']}` (hash `{report['dataset_hash'][:12]}`)",
        f"- Cases: {report['case_count']} × repeat {report['repeat']} = {overall['runs']} runs",
        f"- Filter: {report['filter'] or 'none'}",
        "",
        "## Overall",
        "",
        "| Metric | Value |",
        "|---|---|",
    ]
    lines += [f"| {name} | {_fmt(value, name)} |" for name, value in overall.items()]
    columns = (
        "runs", "task_success_rate", "numeric_accuracy", "expected_tool_hit_rate",
        "grounding_pass_rate", "approval_compliance_rate", "latency_ms_p50",
    )
    lines += [
        "",
        "## By category",
        "",
        "| Category | " + " | ".join(columns) + " |",
        "|---|" + "---|" * len(columns),
    ]
    for category, values in report["by_category"].items():
        lines.append(f"| {category} | " + " | ".join(_fmt(values[c], c) for c in columns) + " |")
    failed = [
        (case_id, info) for case_id, info in report["cases"].items() if info["pass_rate"] != 1.0
    ]
    lines += ["", f"## Cases not passing every run ({len(failed)})", ""]
    if not failed:
        lines.append("None.")
    for case_id, info in failed:
        notes = "; ".join(n for run in info["runs"] for n in run["notes"]) or "see JSON"
        rate = _fmt(info["pass_rate"], "pass_rate")
        lines.append(f"- `{case_id}` ({info['category']}, pass rate {rate}): {notes}")
    return "\n".join(lines) + "\n"
