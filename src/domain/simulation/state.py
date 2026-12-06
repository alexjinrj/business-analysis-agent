from __future__ import annotations

import hashlib
import json
from bisect import insort
from collections.abc import Hashable
from copy import deepcopy
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Literal, cast

from domain.serialization import canonical_hash, canonical_json
from domain.simulation.models import ActivityRunStatus, StateRecord, StateRecordChange
from domain.snapshot.models import DataSnapshot


def _decimal(value: object) -> Decimal:
    return Decimal(str(value))


@dataclass
class SimulationState:
    """The simulator's mutable working copy of the business, built from a DataSnapshot."""

    scope_id: str
    project_id: str
    records: dict[str, StateRecord]
    state_version: int = 0
    _pending_changes: list[StateRecordChange] = field(default_factory=list)
    _pending_event_ids: list[str] = field(default_factory=list)
    _event_sequence: int = 0
    _activity_sequence: int = 0
    # Indexes kept in step with ``records`` by create_record/update, so lookups do not scan
    # the whole state (which grows with every event and activity run).
    _ids_by_type: dict[str, list[str]] = field(default_factory=dict, repr=False)
    _ids_by_kind: dict[str, list[str]] = field(default_factory=dict, repr=False)
    _field_index: dict[tuple[str, str], dict[Hashable, list[str]]] = field(
        default_factory=dict, repr=False
    )
    _item_cache: dict[str, dict[str, Decimal]] = field(default_factory=dict, repr=False)
    # record ID -> (record object, its canonical JSON entry). Records are replaced, never
    # mutated, on update, so an entry is valid while the same object is stored.
    _json_cache: dict[str, tuple[StateRecord, str]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        for record_id in sorted(self.records):
            record = self.records[record_id]
            self._ids_by_type.setdefault(record.record_type, []).append(record_id)
            self._ids_by_kind.setdefault(record.record_kind, []).append(record_id)

    def records_of_type(self, record_type: str) -> list[StateRecord]:
        """Records of one type, ordered by record ID."""

        return [self.records[i] for i in self._ids_by_type.get(record_type, ())]

    def records_of_kind(self, record_kind: str) -> list[StateRecord]:
        """Records of one kind, ordered by record ID."""

        return [self.records[i] for i in self._ids_by_kind.get(record_kind, ())]

    def record(self, record_id: str) -> StateRecord:
        try:
            return self.records[record_id]
        except KeyError as exc:
            raise ValueError(f"state record does not exist: {record_id}") from exc

    def _index(self, record_type: str, field_name: str) -> dict[Hashable, list[str]]:
        key = (record_type, field_name)
        index = self._field_index.get(key)
        if index is None:
            index = {}
            for record_id in self._ids_by_type.get(record_type, ()):
                value = self.records[record_id].data.get(field_name)
                if isinstance(value, Hashable):
                    index.setdefault(value, []).append(record_id)
            self._field_index[key] = index
        return index

    def related(self, object_type: str, match_field: str, value: object) -> StateRecord:
        if isinstance(value, Hashable):
            ids = self._index(object_type, match_field).get(value, [])
            matches = [self.records[i] for i in ids]
        else:  # unhashable values cannot be indexed; scan this type only
            matches = [
                record
                for record in self.records_of_type(object_type)
                if record.data.get(match_field) == value
            ]
        if len(matches) != 1:
            raise ValueError(
                f"expected one {object_type} where {match_field}={value!r}; found {len(matches)}"
            )
        return matches[0]

    def update(self, record_id: str, field_name: str, value: Any) -> StateRecord:
        current = self.record(record_id)
        before = current.data.get(field_name)
        if before == value:
            return current
        data = deepcopy(current.data)
        data[field_name] = value
        updated = current.model_copy(update={"data": data, "version": current.version + 1})
        self.records[record_id] = updated
        index = self._field_index.get((current.record_type, field_name))
        if index is not None:
            if isinstance(before, Hashable) and record_id in index.get(before, []):
                index[before].remove(record_id)
            if isinstance(value, Hashable):
                index.setdefault(value, []).append(record_id)
        if current.record_type == "item":
            self._item_cache.clear()
        self.state_version += 1
        self._pending_changes.append(
            StateRecordChange(
                record_id=record_id,
                record_kind=current.record_kind,
                record_type=current.record_type,
                operation="updated",
                changed_fields={field_name: {"before": before, "after": value}},
            )
        )
        return updated

    def create_record(self, record: StateRecord) -> StateRecord:
        if record.record_id in self.records:
            raise ValueError(f"state record already exists: {record.record_id}")
        self.records[record.record_id] = record
        insort(self._ids_by_type.setdefault(record.record_type, []), record.record_id)
        insort(self._ids_by_kind.setdefault(record.record_kind, []), record.record_id)
        for (record_type, field_name), index in self._field_index.items():
            value = record.data.get(field_name)
            if record_type == record.record_type and isinstance(value, Hashable):
                index.setdefault(value, []).append(record.record_id)
        if record.record_type == "item":
            self._item_cache.clear()
        self.state_version += 1
        self._pending_changes.append(
            StateRecordChange(
                record_id=record.record_id,
                record_kind=record.record_kind,
                record_type=record.record_type,
                operation="created",
                changed_fields=deepcopy(record.data),
            )
        )
        if record.record_kind == "event":
            self._pending_event_ids.append(record.record_id)
        return record

    def append_event(
        self,
        event_type: str,
        references: tuple[str, ...],
        simulated_hour: Decimal,
        data: dict[str, Any] | None = None,
    ) -> StateRecord:
        self._event_sequence += 1
        return self.create_record(
            StateRecord(
                record_id=f"event:{self._event_sequence:08d}",
                record_kind="event",
                record_type=event_type,
                project_id=self.project_id,
                data={"simulated_hour": simulated_hour, **(data or {})},
                references=references,
            )
        )

    def start_activity(
        self,
        process_id: str,
        activity_id: str,
        subject_record_id: str,
        references: tuple[str, ...],
        simulated_hour: Decimal,
    ) -> str:
        self._activity_sequence += 1
        record_id = (
            f"activity_run:{process_id}:{activity_id}:"
            f"{subject_record_id}:{self._activity_sequence:08d}"
        )
        self.create_record(
            StateRecord(
                record_id=record_id,
                record_kind="activity_run",
                record_type=activity_id,
                project_id=self.project_id,
                data={
                    "process_id": process_id,
                    "activity_id": activity_id,
                    "subject_record_id": subject_record_id,
                    "status": "waiting",
                    "started_hour": simulated_hour,
                },
                references=references,
            )
        )
        return record_id

    def complete_activity(self, record_id: str, simulated_hour: Decimal) -> None:
        self.update(record_id, "status", "completed")
        self.update(record_id, "completed_hour", simulated_hour)

    def mark_activity_running(self, record_id: str, simulated_hour: Decimal) -> None:
        self.update(record_id, "status", "running")
        self.update(record_id, "started_hour", simulated_hour)

    def state_hash(self, simulated_hour: Decimal) -> str:
        """Fingerprint of the working copy at one checkpoint.

        Byte-identical to ``canonical_hash`` of the dict below with ``"records": self.records``,
        but each record is serialized once per version instead of at every checkpoint.
        """

        placeholder = "\u0000records\u0000"
        outer = canonical_json(
            {
                "scope_id": self.scope_id,
                "project_id": self.project_id,
                "state_version": self.state_version,
                "simulated_hour": simulated_hour,
                "as_of_time": None,
                "process_definition_hash": None,
                "records": placeholder,
                "state_type": "simulated",
            }
        )
        entries = []
        for record_id in sorted(self.records):
            record = self.records[record_id]
            cached = self._json_cache.get(record_id)
            if cached is None or cached[0] is not record:
                entry = json.dumps(record_id, ensure_ascii=False) + ":" + canonical_json(record)
                self._json_cache[record_id] = (record, entry)
            else:
                entry = cached[1]
            entries.append(entry)
        document = outer.replace(
            json.dumps(placeholder, ensure_ascii=False), "{" + ",".join(entries) + "}", 1
        )
        return hashlib.sha256(document.encode("utf-8")).hexdigest()

    def _full_state_hash(self, simulated_hour: Decimal) -> str:
        """Reference implementation of ``state_hash`` (used by tests)."""

        return canonical_hash(
            {
                "scope_id": self.scope_id,
                "project_id": self.project_id,
                "state_version": self.state_version,
                "simulated_hour": simulated_hour,
                "as_of_time": None,
                "process_definition_hash": None,
                "records": self.records,
                "state_type": "simulated",
            }
        )

    def active_activities(self) -> tuple[ActivityRunStatus, ...]:
        return tuple(
            ActivityRunStatus(
                activity_id=str(record.data["activity_id"]),
                subject_record_id=str(record.data["subject_record_id"]),
                status=cast(Literal["waiting", "running", "completed"], record.data["status"]),
            )
            for record in self.records_of_kind("activity_run")
            if record.data.get("status") in {"waiting", "running"}
        )

    def drain_checkpoint_changes(
        self,
    ) -> tuple[tuple[StateRecordChange, ...], tuple[str, ...]]:
        changes = tuple(self._pending_changes)
        event_ids = tuple(self._pending_event_ids)
        self._pending_changes.clear()
        self._pending_event_ids.clear()
        return changes, event_ids

    def _item_values(self, field_name: str) -> dict[str, Decimal]:
        cached = self._item_cache.get(field_name)
        if cached is None:
            cached = {
                str(record.data["sku"]): _decimal(record.data[field_name])
                for record in self.records_of_type("item")
            }
            self._item_cache[field_name] = cached
        return cached

    @property
    def item_costs(self) -> dict[str, Decimal]:
        return self._item_values("standard_cost")

    @property
    def item_prices(self) -> dict[str, Decimal]:
        return self._item_values("list_price")

    @property
    def resource_capacities(self) -> dict[str, int]:
        capacities: dict[str, int] = {}
        for record in self.records_of_type("resource_capacity"):
            resource_type = str(record.data["resource_type"])
            capacity = max(1, int(_decimal(record.data["capacity_units"])))
            capacities[resource_type] = max(capacities.get(resource_type, 0), capacity)
        return capacities

    def balance(self, account_code: str) -> Decimal:
        record = self.related("balance", "account_code", account_code)
        return _decimal(record.data["amount"])


def snapshot_to_state(
    snapshot: DataSnapshot,
    *,
    require_simulation_readiness: bool = True,
) -> SimulationState:
    """Convert an immutable snapshot into an isolated object-centric state store."""
    source_records = [deepcopy(record.model_dump(mode="python")) for record in snapshot.records]
    items_by_id: dict[str, dict[str, Any]] = {}
    for record in source_records:
        if record["record_type"] == "item":
            items_by_id[str(record["data"]["id"])] = record["data"]

    records: dict[str, StateRecord] = {}
    # One position per SKU, summed over warehouses: processes look stock up by SKU, and the
    # operating model aggregates the same way. Per-warehouse quantities are kept for reference.
    positions: dict[str, dict[str, Any]] = {}
    for source in source_records:
        source_type = str(source["record_type"])
        source_key = str(source["record_key"])
        data = source["data"]
        record_type = source_type
        record_id = f"{source_type}:{source_key}"
        record_kind: Literal["object", "event"] = (
            "event" if source_type == "business_event" else "object"
        )

        if source_type == "inventory":
            item = items_by_id[str(data["item_id"])]
            sku = str(item["sku"])
            warehouse = str(data.get("warehouse") or "main")
            quantity = _decimal(data["quantity"])
            position = positions.get(sku)
            if position is None:
                positions[sku] = {
                    **data,
                    "sku": sku,
                    "warehouse_quantities": {warehouse: quantity},
                }
            else:
                by_warehouse = position["warehouse_quantities"]
                by_warehouse[warehouse] = by_warehouse.get(warehouse, Decimal("0")) + quantity
            continue
        elif source_type == "resource":
            record_type = "resource_capacity"
        elif source_type == "business_object":
            details = data.get("details", {})
            record_type = str(data["object_type"])
            record_id = str(data["id"])
            data = {
                **data,
                "sku": str(details.get("sku", "")),
                "due_at": details.get("due_date", data["entered_node_at"]),
                "current_activity_id": str(data["current_node_id"]),
            }
        records[record_id] = StateRecord(
            record_id=record_id,
            record_kind=record_kind,
            record_type=record_type,
            project_id=snapshot.manifest.company_id,
            data=data,
            state_type="simulated",
        )

    # An item with no stock row has zero stock: orders for it wait, they do not crash the run.
    for item in items_by_id.values():
        sku = str(item["sku"])
        if sku not in positions:
            positions[sku] = {"item_id": item["id"], "sku": sku, "warehouse_quantities": {}}

    for sku, position in positions.items():
        total = sum(position["warehouse_quantities"].values(), Decimal("0"))
        record_id = f"inventory_position:{sku}"
        records[record_id] = StateRecord(
            record_id=record_id,
            record_kind="object",
            record_type="inventory_position",
            project_id=snapshot.manifest.company_id,
            data={
                **position,
                "warehouse_id": ",".join(sorted(position["warehouse_quantities"])),
                "quantity": total,
                "quantity_on_hand": total,
                "quantity_reserved": Decimal("0"),
                "quantity_available": total,
            },
            state_type="simulated",
        )

    state = SimulationState(
        scope_id=snapshot.manifest.snapshot_id,
        project_id=snapshot.manifest.company_id,
        records=records,
    )
    if require_simulation_readiness:
        missing_skus = sorted(
            str(record.data["object_number"])
            for object_type in ("sales_order", "purchase_order")
            for record in state.records_of_type(object_type)
            if not record.data.get("sku")
        )
        if missing_skus:
            raise ValueError(
                f"snapshot business objects are missing SKU details: {missing_skus[:3]}"
            )
        required_balances = {"CASH", "ACCOUNTS_RECEIVABLE", "ACCOUNTS_PAYABLE"}
        available_balances = {
            str(record.data["account_code"]) for record in state.records_of_type("balance")
        }
        missing_balances = sorted(required_balances - available_balances)
        if missing_balances:
            raise ValueError(f"snapshot is missing opening balances: {missing_balances}")
        required_resources = {
            "sales_staff",
            "warehouse_staff",
            "finance_staff",
            "purchasing_staff",
        }
        missing_resources = sorted(required_resources - state.resource_capacities.keys())
        if missing_resources:
            raise ValueError(f"snapshot is missing resource capacity: {missing_resources}")
    state.drain_checkpoint_changes()
    return state
