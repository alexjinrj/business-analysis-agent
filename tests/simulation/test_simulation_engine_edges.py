"""Engine edge cases from the P1 review: day-0 events, concurrent capacity cuts, naive dates,
and stock released before the state shows it."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine
from test_simulation_review_fixes import SKU, _po, _so, _stock, build

from domain.simulation import run_simulation
from domain.simulation.state import SimulationState
from domain.snapshot.models import DataSnapshot, SnapshotRecord


def _event(event_type: str, day: str = "0", **payload: Any) -> Any:
    from domain.simulation.models import ScenarioEvent

    return ScenarioEvent(event_type=event_type, effective_day=Decimal(day), payload=payload)


def test_day_zero_replenishment_is_in_place_before_orders_move(
    engine: Engine, tmp_path: Path
) -> None:
    bundle = build(
        engine, tmp_path, sales=[_so("SO-1", "backlog", 5)], inventory=[_stock(SKU, 0)]
    )
    result = run_simulation(
        bundle, [_event("inventory_replenishment", sku=SKU, quantity="5")], 2, 42
    )
    assert not [e for e in result.event_trace if e.event_type == "stockout_wait_started"]


def test_day_zero_delay_applies_to_a_purchase_order_already_due(
    engine: Engine, tmp_path: Path
) -> None:
    overdue = _po("PO-1", "ordered", 10, due_date="2026-09-11T18:00:00+08:00")  # before as-of
    bundle = build(
        engine, tmp_path, sales=[_so("SO-1", "paid", 1)], inventory=[_stock(SKU, 0)],
        purchases=[overdue],
    )
    delay = _event("supplier_delivery_delayed", purchase_order_number="PO-1", days_delta="5")
    result = run_simulation(bundle, [delay], 8, 42)
    [arrived] = [e for e in result.event_trace if e.event_type == "supplier_delivery_arrived"]
    assert arrived.simulated_hour >= Decimal("90")  # about 5 days minus the day it was late


def test_concurrent_capacity_cuts_cannot_take_capacity_below_one(
    engine: Engine, tmp_path: Path
) -> None:
    bundle = build(engine, tmp_path, sales=[_so("SO-1", "paid", 1)], inventory=[_stock(SKU, 0)])
    cut = _event("resource_capacity_changed", resource_type="warehouse_staff", capacity_delta=-2)
    with pytest.raises(ValueError, match="below one"):
        run_simulation(bundle, [cut, cut.model_copy()], 2, 42)  # 3 workers, minus 2, minus 2


def test_due_date_without_time_zone_is_read_as_utc(engine: Engine, tmp_path: Path) -> None:
    bundle = build(
        engine, tmp_path, sales=[_so("SO-1", "paid", 1)], inventory=[_stock(SKU, 0)],
        purchases=[_po("PO-1", "ordered", 10)],
    )
    records = []
    for record in bundle.records:
        data = record.data
        if data.get("object_number") == "PO-1":
            data = {**data, "details": {**data["details"], "due_date": "2026-09-20T10:00:00"}}
        records.append(SnapshotRecord(record_type=record.record_type,
                                      record_key=record.record_key, data=data))
    naive = DataSnapshot(manifest=bundle.manifest, records=tuple(records))
    result = run_simulation(naive, [], 10, 42)
    assert [e for e in result.event_trace if e.event_type == "supplier_delivery_arrived"]


def test_received_stock_is_in_the_state_before_a_waiting_order_takes_it(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = build(
        engine, tmp_path, sales=[_so("SO-1", "backlog", 5)], inventory=[_stock(SKU, 0)],
        purchases=[_po("PO-1", "ordered", 5, due_date="2026-09-14T10:00:00+08:00")],
    )
    seen: list[Decimal] = []
    original = SimulationState.update

    def spy(self: SimulationState, record_id: str, field: str, value: object) -> Any:
        if record_id == f"inventory_position:{SKU}" and field == "quantity_available":
            seen.append(Decimal(str(value)))
        return original(self, record_id, field, value)

    monkeypatch.setattr(SimulationState, "update", spy)
    run_simulation(bundle, [], 5, 42)
    assert seen and min(seen) >= 0, seen


def test_fork_keeps_event_order_across_a_second_boundary(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import UTC, datetime

    import db.simulation_store as simulation_store
    from db.simulation_store import SimulationService

    bundle = build(engine, tmp_path, sales=[_so("SO-1", "paid", 1)], inventory=[_stock(SKU, 0)])
    service = SimulationService(engine)
    session = service.create_session(bundle.manifest.snapshot_id, "parent")
    skus = [f"SKU-{n}" for n in range(5)]
    for sku in skus:
        service.add_event(
            session.simulation_session_id,
            _event("inventory_replenishment", sku=sku, quantity="1"),
        )

    class _Clock(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> Any:
            return datetime(2026, 12, 1, 9, 0, 0, 999_998, tzinfo=UTC)  # 2 µs before a second

    monkeypatch.setattr(simulation_store, "datetime", _Clock)
    child = service.fork_session(session.simulation_session_id, "child")
    assert [e.payload["sku"] for e in child.scenario_events] == skus


def test_item_without_a_stock_row_has_zero_stock(engine: Engine, tmp_path: Path) -> None:
    bundle = build(
        engine, tmp_path, sales=[_so("SO-1", "backlog", 3)], inventory=[_stock(SKU, 0)]
    )
    item_id = next(r.data["id"] for r in bundle.records
                   if r.record_type == "item" and r.data["sku"] == SKU)
    without = DataSnapshot(
        manifest=bundle.manifest,
        records=tuple(r for r in bundle.records
                      if not (r.record_type == "inventory" and r.data["item_id"] == item_id)),
    )
    replenish = _event("inventory_replenishment", sku=SKU, quantity="3")
    result = run_simulation(without, [replenish], 2, 42)  # raised "expected one ..." before
    assert result.summary_metrics.ending_backlog == 0


def test_identical_runs_requested_at_once_simulate_once_and_store_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    import db.simulation_store as simulation_store
    from db.engine import create_schema, make_engine, sqlite_url
    from db.simulation_store import SimulationService

    engine = make_engine(sqlite_url(tmp_path / "runs.db"))  # shared by threads, like processes
    create_schema(engine)

    bundle = build(engine, tmp_path, sales=[_so("SO-1", "backlog", 2)], inventory=[_stock(SKU, 5)])
    same_process = SimulationService(engine)
    other_process = SimulationService(engine)  # its own cache, like a second process
    session = same_process.create_session(bundle.manifest.snapshot_id, "s")
    calls = []
    real = simulation_store.run_simulation
    gate = Barrier(4, timeout=10)

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(simulation_store, "run_simulation", counted)

    def run(service: Any) -> str:
        gate.wait()
        result = service.run_session(
            session.simulation_session_id, bundle, horizon_days=3, random_seed=1
        )
        return str(result.simulation_run_id)

    services = [same_process, same_process, other_process, other_process]
    with ThreadPoolExecutor(max_workers=4) as pool:
        run_ids = list(pool.map(run, services))  # raised IntegrityError before
    assert len(set(run_ids)) == 1
    assert len(calls) <= 2  # at most once per service (process), never once per request


def test_operating_model_counts_stock_held_by_orders_being_picked(
    engine: Engine, tmp_path: Path
) -> None:
    from domain.analytics.operation_model import OperationModel
    from domain.process.catalog import load_runtime_process_catalog

    bundle = build(
        engine, tmp_path,
        sales=[_so("SO-PICK", "picking", 8), _so("SO-NEXT", "backlog", 5)],
        inventory=[_stock(SKU, 10)],
    )
    model = OperationModel.from_snapshot(bundle, load_runtime_process_catalog()).to_dict()
    blocked = [
        o["object_number"] for o in model["objects"] if o.get("blocking_reason")
    ]
    assert blocked == ["SO-NEXT"]  # only 2 of the 10 units are free
    result = run_simulation(bundle, [], 1, 42)  # the simulator agrees
    assert [e for e in result.event_trace if e.event_type == "stockout_wait_started"]


def test_expedited_delivery_arrives_at_the_new_time(engine: Engine, tmp_path: Path) -> None:
    # as of 2026-09-12 23:59 +08:00; due 3 days later (hour ~72)
    po = _po("PO-1", "ordered", 10, due_date="2026-09-15T23:59:00+08:00")
    bundle = build(
        engine, tmp_path, sales=[_so("SO-1", "paid", 1)], inventory=[_stock(SKU, 0)],
        purchases=[po],
    )
    # at hour 12, pull the delivery 2.5 days earlier: due at hour 12
    expedite = _event(
        "supplier_delivery_delayed", day="0.5", purchase_order_number="PO-1", days_delta="-2.5"
    )
    result = run_simulation(bundle, [expedite], 4, 42)
    [arrived] = [e for e in result.event_trace if e.event_type == "supplier_delivery_arrived"]
    assert arrived.simulated_hour < Decimal("13")  # arrived at hour 24 before


def test_operating_model_builds_name_lookups_once(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import domain.analytics.operation_model as operation_model
    from domain.process.catalog import load_runtime_process_catalog

    bundle = build(
        engine, tmp_path,
        sales=[_so(f"SO-{n}", "backlog", 1) for n in range(20)],
        inventory=[_stock(SKU, 10)],
    )
    calls = []
    real = operation_model._names

    def counted(*args: Any) -> dict[str, str]:
        calls.append(args[1])
        return real(*args)

    monkeypatch.setattr(operation_model, "_names", counted)
    operation_model.OperationModel.from_snapshot(bundle, load_runtime_process_catalog())
    assert sorted(calls) == ["customer", "item", "supplier"]  # not once per order


def test_stock_summary_and_diagnosis_use_stock_free_of_reservations(
    engine: Engine, tmp_path: Path
) -> None:
    from domain.analytics.diagnosis import diagnose
    from domain.analytics.operation_model import OperationModel
    from domain.process.catalog import load_runtime_process_catalog

    # 10 on hand, 8 held by an order being picked, 5 more wanted, 3 on the way
    bundle = build(
        engine, tmp_path,
        sales=[_so("SO-PICK", "picking", 8), _so("SO-NEXT", "backlog", 5)],
        inventory=[_stock(SKU, 10)],
        purchases=[_po("PO-1", "ordered", 3)],
    )
    model = OperationModel.from_snapshot(bundle, load_runtime_process_catalog()).to_dict()
    [position] = [s for s in model["inventory_pool"] if s["sku"] == SKU]
    assert Decimal(position["reserved"]) == 8 and Decimal(position["available"]) == 2
    assert Decimal(position["net_after_queue"]) == -3
    assert position["status"] == "shortage"
    causes = [
        cause
        for d in diagnose(model, "order_to_cash.allocate_inventory")["diagnoses"]
        for cause in d["causes"]
        if cause["cause"] == "stock_shortage"
    ]
    [sku] = causes[0]["skus"]
    assert Decimal(sku["shortfall"]) == 3  # 5 wanted, 2 free
    assert sku["covered_by_incoming"] is True  # the 3 on the way cover it


def test_average_wait_counts_queueing_not_work_and_includes_unfinished_orders(
    engine: Engine, tmp_path: Path
) -> None:
    # SO-FREE gets the only unit at once; SO-STUCK waits the whole day for stock
    bundle = build(
        engine, tmp_path,
        sales=[_so("SO-FREE", "backlog", 1), _so("SO-STUCK", "backlog", 5)],
        inventory=[_stock(SKU, 1)],
    )
    metrics = run_simulation(bundle, [], 1, 42).summary_metrics
    # (0 h + 24 h) / 2 orders; the time SO-FREE spends being worked on is not waiting
    assert metrics.average_waiting_hours == Decimal("12")
    assert metrics.average_cycle_hours > 0  # SO-FREE's start-to-finish time, reported apart
