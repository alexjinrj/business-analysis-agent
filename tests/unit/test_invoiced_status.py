"""An invoiced order has shipped (sales) or been received (purchases): not open, not overdue."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from domain.analytics.metrics import inventory_risk, sales_summary

AS_OF = datetime(2026, 6, 1, tzinfo=UTC)


def _so(status: str) -> dict[str, Any]:
    return {
        "status": status,
        "sku": "SKU-1",
        "quantity": Decimal("10"),
        "amount": Decimal("100"),
        "due_date": "2026-05-01T00:00:00+00:00",  # in the past
    }


def test_invoiced_sales_order_is_fulfilled_and_not_overdue() -> None:
    summary = sales_summary([_so("invoiced"), _so("open")], as_of=AS_OF)
    assert summary["fulfilled_order_count"] == 1
    assert summary["overdue_orders"] == 1  # only the open one


def test_invoiced_sales_order_is_not_pending_demand() -> None:
    items = [{"sku": "SKU-1", "name": "Widget", "reorder_point": Decimal("1")}]
    inventory = [{"sku": "SKU-1", "quantity": Decimal("5")}]
    [risk] = inventory_risk(items, inventory, [_so("invoiced")])
    assert risk["pending_demand"] == 0
