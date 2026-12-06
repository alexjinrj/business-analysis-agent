"""Regression tests for the simulation code-review findings (one section per finding).

Each test builds a small dataset from ``synthetic_sme`` with only the orders and stock the
scenario needs, imports it, and simulates the resulting snapshot.
"""

from __future__ import annotations

import csv
import shutil
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import yaml
from sqlalchemy import Engine

import db.simulation_store as simulation_store
from db.ingest.csv_validation import parse_and_validate
from db.ingest.importer import import_demo_dataset
from db.simulation_store import SimulationService
from db.snapshots import SnapshotStore
from domain.process.catalog import load_runtime_process_catalog
from domain.simulation import run_simulation, snapshot_to_state
from domain.simulation.models import ScenarioEvent, SimulationRunResult
from domain.snapshot.models import DataSnapshot

SOURCE = Path(__file__).parents[2] / "datasets/synthetic_sme"
PROCESS_YAML = Path(__file__).parents[2] / "src/domain/process/yaml/processes"
AS_OF = "2026-09-12T23:59:00+08:00"
SKU, OTHER_SKU = "KB-M87", "MO-W10"


def _so(number: str, status: str, quantity: int, *, priority: int = 0,
        order_date: str = "2026-09-01T10:00:00+08:00", sku: str = SKU) -> dict[str, Any]:
    return {
        "order_number": number, "customer_number": "CUST-001", "sku": sku,
        "quantity": quantity, "unit_price": "89.0000", "order_date": order_date,
        "due_date": "2026-09-30T18:00:00+08:00", "status": status, "priority": priority,
        "data_origin": "synthetic", "source_record_id": f"so:{number}",
    }


def _po(number: str, status: str, quantity: int, *, sku: str = SKU,
        due_date: str = "2026-09-20T18:00:00+08:00") -> dict[str, Any]:
    return {
        "order_number": number, "supplier_number": "SUPP-KEY01", "sku": sku,
        "quantity": quantity, "unit_cost": "45.0000", "order_date": "2026-09-01T09:00:00+08:00",
        "due_date": due_date, "status": status, "priority": 0, "data_origin": "synthetic",
        "source_record_id": f"po:{number}",
    }


def _stock(sku: str, quantity: int, warehouse: str = "SG-WH-01") -> dict[str, Any]:
    return {
        "sku": sku, "warehouse": warehouse, "quantity": quantity, "business_timestamp": AS_OF,
        "data_origin": "synthetic", "source_record_id": f"inv:{sku}:{warehouse}",
    }


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open(encoding="utf-8", newline="") as handle:
        header = next(csv.reader(handle))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)


def build(
    engine: Engine,
    tmp_path: Path,
    *,
    sales: list[dict[str, Any]],
    inventory: list[dict[str, Any]],
    purchases: list[dict[str, Any]] | None = None,
) -> DataSnapshot:
    data = tmp_path / "data"
    shutil.copytree(SOURCE, data)
    _write(data / "sales_orders.csv", sales)
    # every SKU needs a stock row; keep the other SKUs at zero unless the test sets them
    stocked = {row["sku"] for row in inventory}
    with (SOURCE / "items.csv").open(encoding="utf-8") as handle:
        skus = [row["sku"] for row in csv.DictReader(handle)]
    _write(data / "inventory.csv", inventory + [_stock(s, 0) for s in skus if s not in stocked])
    _write(data / "purchase_orders.csv", purchases or [_po("PO-DONE", "paid", 1, sku=OTHER_SKU)])
    import_demo_dataset(engine, data)
    store = SnapshotStore(engine)
    manifest = store.create_snapshot(datetime.fromisoformat(AS_OF))
    return store.load_snapshot(manifest.snapshot_id)


def _field_history(result: SimulationRunResult, record_id: str, field: str) -> list[Decimal]:
    values = []
    for checkpoint in result.checkpoints:
        for change in checkpoint.changes:
            if change.record_id == record_id and field in change.changed_fields:
                values.append(Decimal(str(change.changed_fields[field]["after"])))
    return values


def _events(result: SimulationRunResult, event_type: str) -> list[str]:
    return [
        str(item.details.get("object_number", item.object_id))
        for item in result.event_trace
        if item.event_type == event_type
    ]


# 1. Allocation must read the stock after waiting, not the value it saw before. ----------


def test_allocation_reads_current_stock(engine: Engine, tmp_path: Path) -> None:
    bundle = build(
        engine, tmp_path,
        sales=[_so("SO-6", "backlog", 6), _so("SO-4", "backlog", 4)],
        inventory=[_stock(SKU, 10)],
    )
    replenish = ScenarioEvent(
        event_type="inventory_replenishment", effective_day=Decimal("1"),
        payload={"sku": SKU, "quantity": "5"},
    )
    result = run_simulation(bundle, [replenish], 3, 42)
    position = f"inventory_position:{SKU}"
    available = _field_history(result, position, "quantity_available")
    assert available[:2] == [Decimal("6"), Decimal("0")]  # 10 - 4 (SO-4 sorts first), - 6
    assert available[-1] == Decimal("5")  # only the replenishment is left
    assert min(available) >= 0
    assert _field_history(result, position, "quantity_on_hand")[-1] == Decimal("5")
    assert _field_history(result, position, "quantity_reserved")[-1] == Decimal("0")


def test_waiting_order_takes_replenished_stock_once(engine: Engine, tmp_path: Path) -> None:
    bundle = build(
        engine, tmp_path,
        sales=[_so("SO-6", "backlog", 6), _so("SO-8", "backlog", 8, order_date=AS_OF)],
        inventory=[_stock(SKU, 10)],
    )
    replenish = ScenarioEvent(
        event_type="inventory_replenishment", effective_day=Decimal("1"),
        payload={"sku": SKU, "quantity": "4"},
    )
    result = run_simulation(bundle, [replenish], 3, 42)
    available = _field_history(result, f"inventory_position:{SKU}", "quantity_available")
    assert min(available) >= 0
    assert available[-1] == Decimal("0")  # 10 + 4 - 6 - 8
    assert "SO-8" in _events(result, "inventory_allocated")


# 2. Stock in several warehouses is summed per SKU, not overwritten. ---------------------


def test_stock_in_several_warehouses_is_summed(engine: Engine, tmp_path: Path) -> None:
    bundle = build(
        engine, tmp_path,
        sales=[_so("SO-1", "paid", 1)],
        inventory=[_stock(SKU, 20, "SG-WH-01"), _stock(SKU, 30, "SG-WH-02")],
    )
    position = snapshot_to_state(bundle).related("inventory_position", "sku", SKU)
    assert position.data["quantity_on_hand"] == Decimal("50")
    assert position.data["quantity_available"] == Decimal("50")
    assert position.data["warehouse_quantities"] == {
        "SG-WH-01": Decimal("20"), "SG-WH-02": Decimal("30"),
    }


# 3. Orders in every unfinished status continue, from the right step. ------------------


def test_orders_in_every_open_status_continue(engine: Engine, tmp_path: Path) -> None:
    bundle = build(
        engine, tmp_path,
        sales=[
            _so("SO-APPROVED", "approved", 2),
            _so("SO-SHIPPED", "shipped", 3),
            _so("SO-INVOICED", "invoiced", 1),
            _so("SO-PAID", "paid", 1),
        ],
        inventory=[_stock(SKU, 10)],
        purchases=[_po("PO-ORDERED", "ordered", 5), _po("PO-RECEIVED", "received", 4)],
    )
    result = run_simulation(bundle, [], 10, 42)

    # approved: continues at allocation (approval is not repeated)
    assert "SO-APPROVED" in _events(result, "inventory_allocated")
    assert "SO-APPROVED" not in _events(result, "order_approved")
    assert "SO-APPROVED" in _events(result, "customer_invoiced")
    # shipped: goods are not shipped twice; it is invoiced next
    assert "SO-SHIPPED" not in _events(result, "goods_shipped")
    assert "SO-SHIPPED" in _events(result, "customer_invoiced")
    # invoiced: only the payment is left
    assert "SO-INVOICED" not in _events(result, "customer_invoiced")
    assert "SO-INVOICED" in _events(result, "customer_payment_received")
    # paid: finished
    assert "SO-PAID" not in " ".join(item.object_id for item in result.event_trace)
    metrics = result.summary_metrics
    assert metrics.ending_backlog == 0
    assert metrics.revenue > 0
    # purchase orders: ordered waits for delivery; received is invoiced, not received again
    receipts = [i for i in result.accounting_impacts if i.event_type == "goods_received"]
    invoices = [i for i in result.accounting_impacts if i.event_type == "supplier_invoice_recorded"]
    assert len(receipts) == 1  # PO-ORDERED only
    assert len(invoices) == 2  # PO-ORDERED and PO-RECEIVED


# 4. Non-finite numbers are rejected by CSV validation. ---------------------------------


@pytest.mark.parametrize("bad", ["Infinity", "-Infinity", "NaN", "sNaN"])
def test_non_finite_numbers_are_rejected(tmp_path: Path, bad: str) -> None:
    path = tmp_path / "items.csv"
    shutil.copy(SOURCE / "items.csv", path)
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows[0]["standard_cost"] = bad
    _write(path, rows)
    report = parse_and_validate(path, "items", "adventureworks-v1")
    assert not report.valid
    assert any("finite" in issue.message for issue in report.issues)


def test_dataset_with_infinity_is_not_imported(engine: Engine, tmp_path: Path) -> None:
    data = tmp_path / "data"
    shutil.copytree(SOURCE, data)
    with (data / "items.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows[0]["standard_cost"] = "Infinity"
    _write(data / "items.csv", rows)
    with pytest.raises(Exception, match="(?i)invalid|finite"):
        import_demo_dataset(engine, data)


# 5. The process definitions the app loaded are the ones the run uses. -----------------


def test_runs_use_the_configured_process_catalog(
    engine: Engine, tmp_path: Path
) -> None:
    bundle = build(
        engine, tmp_path, sales=[_so("SO-SHIPPED", "shipped", 1)], inventory=[_stock(SKU, 5)]
    )
    custom = tmp_path / "config"
    custom.mkdir()
    for name in ("order_to_cash.yaml", "procure_to_pay.yaml"):
        shutil.copy(PROCESS_YAML / name, custom / name)
    raw = yaml.safe_load((custom / "order_to_cash.yaml").read_text(encoding="utf-8"))
    raw["parameters"]["customer_payment_delay_hours"] = 24
    (custom / "order_to_cash.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")

    default_service = SimulationService(engine)
    custom_service = SimulationService(engine, load_runtime_process_catalog(custom))
    paid: dict[str, list[str]] = {}
    for label, service in (("default", default_service), ("custom", custom_service)):
        session = service.create_session(bundle.manifest.snapshot_id, label)
        result = service.run_session(
            session.simulation_session_id, bundle, horizon_days=3, random_seed=42
        )
        paid[label] = _events(result, "customer_payment_received")
    assert paid == {"default": [], "custom": ["SO-SHIPPED"]}


# 6. Work still running at the horizon counts toward utilisation. -----------------------


def test_utilisation_counts_work_in_progress(engine: Engine, tmp_path: Path) -> None:
    bundle = build(engine, tmp_path, sales=[_so("SO-1", "backlog", 1)], inventory=[_stock(SKU, 5)])
    slow_pick = ScenarioEvent(
        event_type="activity_duration_changed", effective_day=Decimal("0"),
        payload={"process_id": "order_to_cash", "activity_id": "pick_and_pack", "hours": "48"},
    )
    result = run_simulation(bundle, [slow_pick], 1, 42)
    utilisation = result.summary_metrics.resource_utilization
    assert "order_to_cash.pick_and_pack" in utilisation
    assert utilisation["order_to_cash.pick_and_pack"] > 0


# 7. Stock goes to orders by priority, as in the operating model. -----------------------


@pytest.mark.parametrize(("low_number", "high_number"), [("SO-A", "SO-B"), ("SO-B", "SO-A")])
def test_scarce_stock_goes_to_the_higher_priority_order(
    engine: Engine, tmp_path: Path, low_number: str, high_number: str
) -> None:
    """Both name orders, so the low-priority order is first by record ID in one of them."""

    bundle = build(
        engine, tmp_path,
        sales=[
            _so(low_number, "backlog", 1, priority=0, order_date="2026-09-01T10:00:00+08:00"),
            _so(high_number, "backlog", 1, priority=5, order_date="2026-09-10T10:00:00+08:00"),
        ],
        inventory=[_stock(SKU, 1)],
    )
    result = run_simulation(bundle, [], 2, 42)
    low = snapshot_to_state(bundle).related("sales_order", "object_number", low_number)
    assert _events(result, "inventory_allocated") == [high_number]
    assert _events(result, "stockout_wait_started") == [low.record_id]


# 8. Lookups use indexes that stay correct as records change. ---------------------------


def test_state_indexes_follow_updates_and_new_records(engine: Engine, tmp_path: Path) -> None:
    bundle = build(engine, tmp_path, sales=[_so("SO-1", "backlog", 1)], inventory=[_stock(SKU, 5)])
    state = snapshot_to_state(bundle)
    order = state.related("sales_order", "object_number", "SO-1")
    state.update(order.record_id, "object_number", "SO-1-RENAMED")
    assert state.related("sales_order", "object_number", "SO-1-RENAMED").record_id == (
        order.record_id
    )
    with pytest.raises(ValueError):
        state.related("sales_order", "object_number", "SO-1")
    state.append_event("test_event", (order.record_id,), Decimal("1"))
    assert [r.record_type for r in state.records_of_kind("event")] == ["test_event"]
    assert state.item_costs[SKU] == Decimal("45.0000")


def test_lookups_do_not_scan_the_state(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = build(engine, tmp_path, sales=[_so("SO-1", "backlog", 1)], inventory=[_stock(SKU, 5)])
    state = snapshot_to_state(bundle)
    for hour in range(50):  # the state grows with events, as during a run
        state.append_event("tick", (), Decimal(hour))
    scans = 0
    real = type(state).records_of_type

    def counting(self: Any, record_type: str) -> Any:
        nonlocal scans
        scans += 1
        return real(self, record_type)

    monkeypatch.setattr(type(state), "records_of_type", counting)
    for _ in range(100):
        state.related("inventory_position", "sku", SKU)
        state.related("balance", "account_code", "CASH")
        assert state.item_costs[SKU] == Decimal("45.0000")
    assert scans <= 3  # each index or cache is built once, not once per lookup


def test_cached_state_hash_matches_the_full_serialization(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = build(
        engine, tmp_path,
        sales=[_so("SO-6", "backlog", 6), _so("SO-SHIPPED", "shipped", 2)],
        inventory=[_stock(SKU, 10)],
    )
    state = snapshot_to_state(bundle)
    assert state.state_hash(Decimal("0")) == state._full_state_hash(Decimal("0"))
    order = state.related("sales_order", "object_number", "SO-6")
    state.update(order.record_id, "status", "approved")
    state.append_event("tick", (order.record_id,), Decimal("1"))
    assert state.state_hash(Decimal("1")) == state._full_state_hash(Decimal("1"))

    fast = run_simulation(bundle, [], 5, 42)
    monkeypatch.setattr(type(state), "state_hash", type(state)._full_state_hash)
    assert run_simulation(bundle, [], 5, 42).result_hash == fast.result_hash


# 9. A repeated run reuses the result; the stored run can be read back. -----------------


def test_repeated_run_reuses_the_result(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = build(engine, tmp_path, sales=[_so("SO-1", "backlog", 1)], inventory=[_stock(SKU, 5)])
    calls = 0
    real = simulation_store.run_simulation

    def counting(*args: Any, **kwargs: Any) -> SimulationRunResult:
        nonlocal calls
        calls += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(simulation_store, "run_simulation", counting)
    service = SimulationService(engine)
    session = service.create_session(bundle.manifest.snapshot_id, "reuse")
    first = service.run_session(session.simulation_session_id, bundle, horizon_days=5,
                                random_seed=42)
    second = service.run_session(session.simulation_session_id, bundle, horizon_days=5,
                                 random_seed=42)
    assert calls == 1 and second.simulation_run_id == first.simulation_run_id
    service.run_session(session.simulation_session_id, bundle, horizon_days=6, random_seed=42)
    assert calls == 2  # different inputs simulate again

    stored = service.get_run(first.simulation_run_id)
    assert stored is not None
    assert stored["result_hash"] == first.result_hash
    assert len(stored["event_trace"]) == len(first.event_trace)
    assert [i["event_type"] for i in stored["accounting_impacts"]] == [
        i.event_type for i in first.accounting_impacts
    ]
    assert service.get_run("no-such-run") is None


# ---- Second review (after 059d65b) ----------------------------------------------------


DONE = [_so("SO-DONE", "paid", 1, sku=OTHER_SKU)]  # imports need at least one sales order


def _arrival(number: str, day: str, priority: int, quantity: str = "1") -> ScenarioEvent:
    return ScenarioEvent(
        event_type="order_arrival", effective_day=Decimal(day),
        payload={"sku": SKU, "quantity": quantity, "order_number": number, "priority": priority},
    )


def test_fractional_stock_is_exact(engine: Engine, tmp_path: Path) -> None:
    """0.3 in stock covers orders of 0.1 and 0.2 (no float rounding)."""

    bundle = build(engine, tmp_path, sales=DONE, inventory=[_stock(SKU, 0)])
    stock = ScenarioEvent(
        event_type="inventory_replenishment", effective_day=Decimal("0"),
        payload={"sku": SKU, "quantity": "0.3"},
    )
    orders = [_arrival("SO-01", "0", 0, "0.1"), _arrival("SO-02", "0", 0, "0.2")]
    result = run_simulation(bundle, [stock, *orders], 3, 42)
    assert sorted(_events(result, "inventory_allocated")) == ["SO-01", "SO-02"]
    assert _events(result, "stockout_wait_started") == []
    assert result.summary_metrics.fulfilment_rate == Decimal("1")


def test_open_orders_are_received_before_credit_review(engine: Engine, tmp_path: Path) -> None:
    bundle = build(engine, tmp_path, sales=[_so("SO-OPEN", "open", 1)], inventory=[_stock(SKU, 5)])
    slow_receive = ScenarioEvent(
        event_type="activity_duration_changed", effective_day=Decimal("0"),
        payload={"process_id": "order_to_cash", "activity_id": "receive_order", "hours": "48"},
    )
    result = run_simulation(bundle, [slow_receive], 5, 42)
    assert "SO-OPEN" in _events(result, "order_received")
    invoiced = [
        item.simulated_hour for item in result.event_trace
        if item.event_type == "customer_invoiced"
        and item.details.get("object_number") == "SO-OPEN"
    ]
    assert invoiced and invoiced[0] > Decimal("48")


def test_new_orders_arriving_together_are_served_by_priority(
    engine: Engine, tmp_path: Path
) -> None:
    bundle = build(engine, tmp_path, sales=DONE, inventory=[_stock(SKU, 1)])
    orders = [_arrival("SO-P0", "1", 0), _arrival("SO-P9", "1", 9)]
    result = run_simulation(bundle, orders, 4, 42)
    assert _events(result, "inventory_allocated") == ["SO-P9"]


def test_waiting_orders_get_new_stock_by_priority(engine: Engine, tmp_path: Path) -> None:
    """The low-priority order waits longer, but the high-priority one is served first."""

    bundle = build(engine, tmp_path, sales=DONE, inventory=[_stock(SKU, 0)])
    events = [
        _arrival("SO-EARLY-LOW", "0", 0),
        _arrival("SO-LATE-HIGH", "1", 9),
        ScenarioEvent(
            event_type="inventory_replenishment", effective_day=Decimal("2"),
            payload={"sku": SKU, "quantity": "1"},
        ),
    ]
    result = run_simulation(bundle, events, 4, 42)
    assert _events(result, "inventory_allocated") == ["SO-LATE-HIGH"]


def test_resumed_orders_are_queued_where_they_are(engine: Engine, tmp_path: Path) -> None:
    bundle = build(
        engine, tmp_path, sales=[_so("SO-INVOICED", "invoiced", 1)], inventory=[_stock(SKU, 5)]
    )
    result = run_simulation(bundle, [], 2, 42)
    day0, day1 = result.node_timeline[0].nodes, result.node_timeline[1].nodes
    # day 0 mirrors the operating model; once running, the order waits for payment
    assert day0["order_to_cash.record_customer_invoice"].queued == 1
    assert day1["order_to_cash.record_customer_invoice"].queued == 0
    assert day1["order_to_cash.collect_customer_payment"].queued == 1


def test_reservations_beyond_stock_are_rejected(engine: Engine, tmp_path: Path) -> None:
    bundle = build(
        engine, tmp_path, sales=[_so("SO-PICK", "picking", 6)], inventory=[_stock(SKU, 5)]
    )
    with pytest.raises(ValueError, match="inconsistent data.*KB-M87"):
        run_simulation(bundle, [], 3, 42)


def test_day_zero_checkpoint_replays_from_the_snapshot(engine: Engine, tmp_path: Path) -> None:
    bundle = build(
        engine, tmp_path, sales=[_so("SO-PICK", "picking", 2)], inventory=[_stock(SKU, 5)]
    )
    result = run_simulation(bundle, [], 2, 42)
    day0 = result.checkpoints[0]
    assert day0.changes  # the reservation is recorded
    replay = snapshot_to_state(bundle)
    for change in day0.changes:
        assert change.operation == "updated"
        for field_name, values in change.changed_fields.items():
            replay.update(change.record_id, field_name, values["after"])
    assert replay.state_version == day0.state_version
    assert replay.state_hash(day0.simulated_hour) == day0.state_hash
    position = replay.related("inventory_position", "sku", SKU)
    assert position.data["quantity_reserved"] == Decimal("2")
    assert position.data["quantity_available"] == Decimal("3")


# ---- Third review (after 7380ea2) -----------------------------------------------------


@pytest.mark.parametrize("event_type", ["order_arrival", "inventory_replenishment"])
def test_quantities_finer_than_four_places_are_rejected(event_type: str) -> None:
    with pytest.raises(ValueError, match="4 decimal places"):
        ScenarioEvent(
            event_type=event_type,  # type: ignore[arg-type]
            payload={"sku": SKU, "quantity": "0.00004"},
        )
    # trailing zeros are not extra precision
    ScenarioEvent(
        event_type=event_type,  # type: ignore[arg-type]
        payload={"sku": SKU, "quantity": "1.50000"},
    )


def test_csv_quantities_finer_than_four_places_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "inventory.csv"
    rows = [_stock(SKU, 0)]
    rows[0]["quantity"] = "1.00001"
    shutil.copy(SOURCE / "inventory.csv", path)
    _write(path, rows)
    report = parse_and_validate(path, "inventory", "adventureworks-v1")
    assert not report.valid
    assert any("4 decimal places" in issue.message for issue in report.issues)


def test_stock_units_never_round() -> None:
    from domain.simulation.engine import _units

    assert _units(Decimal("0.3")) == 3000
    with pytest.raises(ValueError, match="4 decimal places"):
        _units(Decimal("0.00004"))


def test_waiting_backlog_is_not_rescanned_per_order() -> None:
    import simpy

    from domain.simulation.engine import StockGate

    env = simpy.Environment()
    gate = StockGate(env, Decimal("0"))
    waiting = [gate.get(Decimal("2"), priority=i % 3) for i in range(4000)]
    assert gate.examined == 0  # queuing at zero stock looks at nobody
    gate.put(Decimal("1"))  # fits no one: still nothing scanned
    assert gate.examined == 0
    gate.put(Decimal("3"))  # 4 units: two orders fit, one pass over the queue
    assert gate.examined == 4000
    served = [event for event in waiting if event.triggered]
    assert len(served) == 2
    # highest priority first (priority 2 = every third order, starting at index 2)
    assert waiting[2].triggered and waiting[5].triggered
