from __future__ import annotations

import uuid
from collections import OrderedDict
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from threading import Lock
from typing import Any, cast

from sqlalchemy import Engine, literal_column, select
from sqlalchemy.orm import Session

from db.engine import write_session
from db.tables.simulation import (
    AccountingImpactRow,
    SimulationEventRow,
    SimulationResultRow,
    SimulationRunRow,
    SimulationSessionRow,
)
from db.tables.snapshots import StateSnapshotRow
from domain.model_types import ScenarioEventType
from domain.process.catalog import RuntimeProcessCatalog, load_runtime_process_catalog
from domain.simulation.engine import run_simulation, scenario_event_hash
from domain.simulation.models import ScenarioEvent, SimulationRunResult, SimulationSession
from domain.snapshot.models import DataSnapshot

RunKey = tuple[str, str, str, str, str, int, int]


class SimulationService:
    """Persist scenario metadata while keeping execution detached from ORM state.

    Runs use ``catalog``, the process definitions the application loaded (``BC_CONFIG_DIR``).
    A run is deterministic in its inputs, so the last few results are kept in memory and a
    repeated run with the same inputs returns the stored result instead of simulating again.
    """

    def __init__(
        self,
        engine: Engine,
        catalog: RuntimeProcessCatalog | None = None,
        *,
        cache_size: int = 8,
    ) -> None:
        self.engine = engine
        self.catalog = catalog if catalog is not None else load_runtime_process_catalog()
        self._cache: OrderedDict[RunKey, SimulationRunResult] = OrderedDict()
        self._cache_size = cache_size
        self._cache_lock = Lock()
        # One computation per run key at a time; [lock, number of callers using it].
        self._key_locks: dict[RunKey, list[Any]] = {}

    def create_session(
        self, base_snapshot_id: str, name: str, description: str = ""
    ) -> SimulationSession:
        with Session(self.engine) as database, database.begin():
            if database.get(StateSnapshotRow, base_snapshot_id) is None:
                raise ValueError("base snapshot does not exist")
            session_id = str(uuid.uuid4())
            database.add(
                SimulationSessionRow(
                    id=session_id,
                    base_snapshot_id=base_snapshot_id,
                    name=name,
                    description=description,
                    parent_session_id=None,
                    created_at=datetime.now(UTC),
                    state_type="simulated",
                )
            )
        return self.get_session(session_id)

    def get_session(self, session_id: str) -> SimulationSession:
        with Session(self.engine) as database:
            row = database.get(SimulationSessionRow, session_id)
            if row is None:
                raise ValueError("simulation session does not exist")
            events = database.scalars(
                select(SimulationEventRow)
                .where(SimulationEventRow.simulation_session_id == session_id)
                .order_by(SimulationEventRow.created_at, SimulationEventRow.id)
            ).all()
            return SimulationSession(
                simulation_session_id=row.id,
                base_snapshot_id=row.base_snapshot_id,
                name=row.name,
                description=row.description,
                parent_session_id=row.parent_session_id,
                scenario_events=tuple(
                    ScenarioEvent(
                        event_type=cast(ScenarioEventType, event.event_type),
                        effective_day=event.effective_day,
                        payload=dict(event.payload),
                    )
                    for event in events
                ),
            )

    def add_event(self, session_id: str, event: ScenarioEvent) -> SimulationSession:
        with Session(self.engine) as database, database.begin():
            if database.get(SimulationSessionRow, session_id) is None:
                raise ValueError("simulation session does not exist")
            database.add(
                SimulationEventRow(
                    id=str(uuid.uuid4()),
                    simulation_session_id=session_id,
                    event_type=event.event_type,
                    effective_day=event.effective_day,
                    payload=event.model_dump(mode="json")["payload"],
                    created_at=datetime.now(UTC),
                )
            )
        return self.get_session(session_id)

    def fork_session(self, session_id: str, name: str) -> SimulationSession:
        parent = self.get_session(session_id)
        child_id = str(uuid.uuid4())
        now = datetime.now(UTC)
        with Session(self.engine) as database, database.begin():
            database.add(
                SimulationSessionRow(
                    id=child_id,
                    base_snapshot_id=parent.base_snapshot_id,
                    name=name,
                    description=parent.description,
                    parent_session_id=parent.simulation_session_id,
                    created_at=now,
                    state_type="simulated",
                )
            )
            # Persist the child before copying events that reference it. This
            # makes foreign-key ordering explicit on SQLite and preserves the
            # fork lineage in the database rather than only in an API response.
            database.flush()
            for index, event in enumerate(parent.scenario_events):
                database.add(
                    SimulationEventRow(
                        id=str(uuid.uuid4()),
                        simulation_session_id=child_id,
                        event_type=event.event_type,
                        effective_day=event.effective_day,
                        payload=event.model_dump(mode="json")["payload"],
                        # strictly increasing, also across a second boundary: keeps the order
                        created_at=now + timedelta(microseconds=index),
                    )
                )
        return self.get_session(child_id)

    def run_session(
        self,
        session_id: str,
        snapshot: DataSnapshot,
        *,
        horizon_days: int,
        random_seed: int,
    ) -> SimulationRunResult:
        configured = self.get_session(session_id)
        if configured.base_snapshot_id != snapshot.manifest.snapshot_id:
            raise ValueError("snapshot does not match the simulation session")
        events = list(configured.scenario_events)
        key: RunKey = (
            session_id,
            snapshot.manifest.snapshot_id,
            snapshot.manifest.content_hash,
            self.catalog.content_hash,
            scenario_event_hash(events),
            horizon_days,
            random_seed,
        )
        with self._cache_lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return cached
            entry = self._key_locks.setdefault(key, [Lock(), 0])
            entry[1] += 1
        try:
            with entry[0]:  # the same run requested twice at once is simulated once
                with self._cache_lock:
                    cached = self._cache.get(key)
                if cached is not None:
                    return cached
                return self._simulate_and_store(key, session_id, snapshot, events)
        finally:
            with self._cache_lock:
                entry[1] -= 1
                if entry[1] == 0:
                    del self._key_locks[key]

    def _simulate_and_store(
        self,
        key: RunKey,
        session_id: str,
        snapshot: DataSnapshot,
        events: list[ScenarioEvent],
    ) -> SimulationRunResult:
        _, _, _, _, _, horizon_days, random_seed = key
        result = run_simulation(snapshot, events, horizon_days, random_seed, catalog=self.catalog)
        persisted_run_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{session_id}:{result.result_hash}"))
        result = result.model_copy(update={"simulation_run_id": persisted_run_id})
        # Check and insert under SQLite's write lock: another process storing the same run
        # (same deterministic ID) waits, then finds it, instead of failing on the primary key.
        with write_session(self.engine) as database:
            existing = database.get(SimulationRunRow, persisted_run_id)
            if existing is None:
                database.add(
                    SimulationRunRow(
                        id=result.simulation_run_id,
                        simulation_session_id=session_id,
                        snapshot_hash=result.snapshot_hash,
                        process_definition_version=result.process_definition_version,
                        process_definition_hash=result.process_definition_hash,
                        scenario_event_hash=result.scenario_event_hash,
                        horizon_days=result.horizon_days,
                        random_seed=result.random_seed,
                        result_hash=result.result_hash,
                        status=result.status,
                        created_at=datetime.now(UTC),
                    )
                )
                database.flush()
                database.add(
                    SimulationResultRow(
                        id=str(uuid.uuid4()),
                        simulation_run_id=result.simulation_run_id,
                        summary_metrics=result.summary_metrics.model_dump(mode="json"),
                        event_trace=[event.model_dump(mode="json") for event in result.event_trace],
                    )
                )
                for impact in result.accounting_impacts:
                    database.add(
                        AccountingImpactRow(
                            id=str(uuid.uuid4()),
                            simulation_run_id=result.simulation_run_id,
                            event_type=impact.event_type,
                            object_id=impact.object_id,
                            simulated_hour=impact.simulated_hour,
                            lines=[line.model_dump(mode="json") for line in impact.lines],
                        )
                    )
        with self._cache_lock:
            self._cache[key] = result
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return result

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        """A stored run with its trace and accounting entries, read back without simulating."""

        with Session(self.engine) as database:
            run = database.get(SimulationRunRow, run_id)
            if run is None:
                return None
            stored = database.scalars(
                select(SimulationResultRow).where(SimulationResultRow.simulation_run_id == run_id)
            ).first()
            impacts = database.scalars(
                select(AccountingImpactRow)
                .where(AccountingImpactRow.simulation_run_id == run_id)
                # rowid keeps insertion (simulation) order within the same hour
                .order_by(AccountingImpactRow.simulated_hour, literal_column("rowid"))
            ).all()
            return {
                "simulation_run_id": run.id,
                "simulation_session_id": run.simulation_session_id,
                "snapshot_hash": run.snapshot_hash,
                "process_definition_version": run.process_definition_version,
                "process_definition_hash": run.process_definition_hash,
                "scenario_event_hash": run.scenario_event_hash,
                "horizon_days": run.horizon_days,
                "random_seed": run.random_seed,
                "result_hash": run.result_hash,
                "status": run.status,
                "summary_metrics": stored.summary_metrics if stored else {},
                "event_trace": stored.event_trace if stored else [],
                "accounting_impacts": [
                    {
                        "event_type": impact.event_type,
                        "object_id": impact.object_id,
                        "simulated_hour": impact.simulated_hour,
                        "lines": impact.lines,
                    }
                    for impact in impacts
                ],
            }

    def compare_runs(
        self, baseline: SimulationRunResult, alternative: SimulationRunResult
    ) -> dict[str, dict[str, Decimal]]:
        if (baseline.horizon_days, baseline.random_seed) != (
            alternative.horizon_days,
            alternative.random_seed,
        ):
            raise ValueError("compared runs must use the same horizon_days and random_seed")
        keys = (
            "ending_backlog",
            "average_waiting_hours",
            "fulfilment_rate",
            "stockout_count",
            "ending_inventory_quantity",
            "ending_inventory_value",
            "revenue",
            "cost_of_goods_sold",
            "gross_profit",
            "accounts_receivable",
            "accounts_payable",
            "ending_cash",
            "minimum_cash",
            "average_cycle_hours",
        )
        first = baseline.summary_metrics.model_dump(mode="python")
        second = alternative.summary_metrics.model_dump(mode="python")
        comparison: dict[str, dict[str, Decimal]] = {}
        for key in keys:
            baseline_value = Decimal(str(first[key]))
            alternative_value = Decimal(str(second[key]))
            comparison[key] = {
                "baseline": baseline_value,
                "alternative": alternative_value,
                "difference": alternative_value - baseline_value,
            }
        baseline_utilization = first["resource_utilization"]
        alternative_utilization = second["resource_utilization"]
        for resource in sorted(set(baseline_utilization) | set(alternative_utilization)):
            baseline_value = Decimal(str(baseline_utilization.get(resource, 0)))
            alternative_value = Decimal(str(alternative_utilization.get(resource, 0)))
            comparison[f"resource_utilization.{resource}"] = {
                "baseline": baseline_value,
                "alternative": alternative_value,
                "difference": alternative_value - baseline_value,
            }
        return comparison
