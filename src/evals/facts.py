"""Expected values for evaluation cases, computed from a dataset with the app's own functions.

Nothing here is a hand-written expectation: every fact is a call into ``domain.analytics``
(metrics, structured queries, diagnosis) or ``domain.simulation`` (matched runs) over a
snapshot of the dataset, the same code the agent's tools run.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal

from domain.analytics.catalog import DatasetSource
from domain.analytics.diagnosis import diagnose
from domain.analytics.metrics import (
    balances_by_account,
    business_performance,
    sales_summary,
)
from domain.analytics.operation_model import OperationModel
from domain.analytics.query import DatasetQuery, run_query
from domain.process.catalog import RuntimeProcessCatalog
from domain.simulation.engine import run_simulation
from domain.simulation.models import ScenarioEvent
from domain.snapshot.models import DataSnapshot
from domain.snapshot.tables import build_tables

FactKind = Literal["count", "money", "ratio", "number", "text", "terms", "direction"]
SIM_HORIZON_DAYS = 30
SIM_SEED = 42

# Words that count as naming a diagnosis cause in an answer.
CAUSE_TERMS: dict[str, list[str]] = {
    "stock_shortage": ["stock", "shortage", "inventory", "缺货", "库存"],
    "staff_capacity": ["staff", "capacity", "worker", "人手", "产能"],
    "unexplained_queue": ["queue", "waiting", "排队"],
}


@dataclass(frozen=True)
class Fact:
    kind: FactKind
    value: Any

    def as_yaml(self) -> dict[str, Any]:
        value = self.value
        if isinstance(value, Decimal):
            value = int(value) if value == value.to_integral() else format(value.normalize(), "f")
        return {"kind": self.kind, "value": value}


def _direction(difference: Decimal) -> str:
    return "up" if difference > 0 else "down" if difference < 0 else "same"


def compute_facts(snapshot: DataSnapshot, catalog: RuntimeProcessCatalog) -> dict[str, Fact]:
    """Every fact the case specs may reference, keyed by name."""

    as_of = snapshot.manifest.as_of_time
    tables = build_tables(snapshot)
    source = DatasetSource(snapshot, catalog)
    facts: dict[str, Fact] = {}

    def query(**spec: Any) -> dict[str, Any]:
        return run_query(DatasetQuery.model_validate(spec), source)

    # Headline metrics (what inspect_snapshot reports).
    sales = sales_summary(tables["sales_orders"], as_of=as_of)
    facts["sales.order_count"] = Fact("count", sales["order_count"])
    facts["sales.backlog_count"] = Fact("count", sales["backlog_count"])
    facts["sales.fulfilment_rate"] = Fact("ratio", sales["fulfilment_rate"])
    facts["sales.overdue_orders"] = Fact("count", sales["overdue_orders"])
    kpis = business_performance(tables, as_of=as_of)["kpis"]
    facts["kpi.gross_margin"] = Fact("ratio", kpis["gross_margin"])
    facts["kpi.revenue"] = Fact("money", kpis["revenue"])
    facts["kpi.inventory_value"] = Fact("money", kpis["inventory_value"])
    facts["kpi.inventory_turnover"] = Fact("number", kpis["inventory_turnover"])
    balances = balances_by_account(tables["opening_balances"])
    for account in ("CASH", "ACCOUNTS_RECEIVABLE"):
        facts[f"balance.{account}"] = Fact("money", balances[account])

    # Structured queries (what query_snapshot_records returns).
    by_status = query(table="sales_orders", group_by="status")
    for group in by_status["groups"]:
        facts[f"query.orders_by_status.{group['status']}"] = Fact("count", group["count"])
    backlog = query(
        table="sales_orders",
        filters=[{"field": "status", "value": "backlog"}],
        metrics=[{"op": "sum", "field": "amount"}],
    )
    facts["query.backlog_value"] = Fact("money", backlog["totals"]["sum_amount"])
    top_supplier = query(
        table="suppliers", sort_by="total_po_value", sort_dir="desc", limit=2
    )["records"]
    if top_supplier[0]["total_po_value"] == top_supplier[1]["total_po_value"]:
        raise ValueError("query-top-supplier is ambiguous on this dataset (tie)")
    facts["query.top_supplier.value"] = Fact("money", top_supplier[0]["total_po_value"])
    facts["query.top_supplier.name"] = Fact("text", top_supplier[0]["name"])
    facts["query.top_supplier.number"] = Fact("text", top_supplier[0]["supplier_number"])
    busiest = query(table="sales_orders", group_by="sku", sort_by="count", limit=2)["groups"]
    if busiest[0]["count"] == busiest[1]["count"]:
        raise ValueError("query-busiest-sku is ambiguous on this dataset (tie)")
    item_names = {r["sku"]: r["name"] for r in tables["items"]}
    facts["query.busiest_sku.count"] = Fact("count", busiest[0]["count"])
    facts["query.busiest_sku.sku"] = Fact("text", busiest[0]["sku"])
    facts["query.busiest_sku.name"] = Fact("text", item_names[busiest[0]["sku"]])
    unhealthy = query(
        table="inventory", filters=[{"field": "stock_status", "op": "ne", "value": "healthy"}]
    )
    facts["query.unhealthy_stock_count"] = Fact("count", unhealthy["matched_count"])
    on_hand = query(table="inventory", metrics=[{"op": "sum", "field": "quantity"}])
    facts["query.total_on_hand"] = Fact("number", on_hand["totals"]["sum_quantity"])
    average = query(table="sales_orders", metrics=[{"op": "avg", "field": "amount"}])
    facts["query.average_order_value"] = Fact("money", average["totals"]["avg_amount"])

    # Diagnosis (what diagnose_bottleneck returns).
    model = OperationModel.from_snapshot(snapshot, catalog).to_dict()
    overall = diagnose(model)
    top = overall["diagnoses"][0]
    facts["diagnose.top_step_node"] = Fact("text", str(top["step"]).split(".")[-1])
    facts["diagnose.top_step_label"] = Fact("text", str(top["label"]))
    facts["diagnose.top_cause_terms"] = Fact("terms", CAUSE_TERMS[top["main_cause"]])
    shortage = next(c for c in top["causes"] if c["cause"] == "stock_shortage")
    skus = shortage["skus"]
    facts["diagnose.top_sku"] = Fact("text", skus[0]["sku"])
    facts["diagnose.top_sku_name"] = Fact("text", skus[0]["item_name"])
    facts["diagnose.shortage_qty"] = Fact("count", Decimal(skus[0]["shortfall"]))
    facts["diagnose.second_sku"] = Fact("text", skus[1]["sku"])
    facts["diagnose.second_sku_name"] = Fact("text", skus[1]["item_name"])
    ship = diagnose(model, "order_to_cash.ship_goods")["diagnoses"][0]
    facts["diagnose.ship_goods_cause_terms"] = Fact("terms", CAUSE_TERMS[ship["main_cause"]])

    # Supplier to propose a replenishment from: the SKU's own history, else the top supplier.
    history = [r for r in tables["purchase_orders"] if r["sku"] == skus[0]["sku"]]
    supplier = history[-1]["supplier_number"] if history else top_supplier[0]["supplier_number"]
    facts["approval.supplier"] = Fact("text", supplier)

    # What-if directions: matched baseline vs alternative runs (domain.simulation).
    baseline = run_simulation(snapshot, [], SIM_HORIZON_DAYS, SIM_SEED).summary_metrics

    def simulated(events: list[ScenarioEvent], metric: str) -> Fact:
        alternative = run_simulation(snapshot, events, SIM_HORIZON_DAYS, SIM_SEED)
        difference = Decimal(str(getattr(alternative.summary_metrics, metric))) - Decimal(
            str(getattr(baseline, metric))
        )
        return Fact("direction", {"metric": metric, "direction": _direction(difference)})

    def event(event_type: Any, payload: dict[str, Any]) -> ScenarioEvent:
        return ScenarioEvent(event_type=event_type, effective_day=Decimal(0), payload=payload)

    facts["sim.add_warehouse_worker"] = simulated(
        [
            event(
                "resource_capacity_changed",
                {"resource_type": "warehouse_staff", "capacity_delta": 1},
            )
        ],
        "average_waiting_hours",
    )
    facts["sim.top_sku_arrival"] = simulated(
        [
            event(
                "inventory_replenishment",
                {"sku": skus[0]["sku"], "quantity": str(Decimal(skus[0]["shortfall"]))},
            )
        ],
        "ending_backlog",
    )
    facts["sim.payment_terms_cash"] = simulated(
        [
            event(
                "process_parameter_changed",
                {
                    "process_id": "order_to_cash",
                    "parameter": "customer_payment_delay_hours",
                    "value": "720",
                },
            )
        ],
        "ending_cash",
    )
    facts["sim.new_demand_revenue"] = simulated(
        [event("order_arrival", {"sku": busiest[0]["sku"], "quantity": "20", "priority": 0})],
        "revenue",
    )
    return facts


FactSource = Callable[[DataSnapshot, RuntimeProcessCatalog], dict[str, Fact]]
