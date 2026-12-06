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
