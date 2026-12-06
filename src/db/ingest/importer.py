"""CSV files → business tables: the only code that writes the company's data.

``CsvImporter.import_dataset`` replaces the whole dataset from 8 files, all or nothing:
map columns → validate every file and the files against each other, in memory →
one transaction stages the files, clears the business tables and commits every row with lineage.
The same transaction records a ``dataset_imports`` row (which dataset is loaded), so the label
survives a restart. ``seed_dataset`` loads a demo dataset into an empty database on first start;
``import_demo_dataset`` switches to one.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, delete, func, select
from sqlalchemy.orm import Session

from db.ingest.contract import DATASET_FILE_ORDER
from db.ingest.csv_validation import (
    SourceInspection,
    ValidationIssue,
    ValidationReport,
    inspect_csv,
    parse_and_validate,
    resolve_field_mapping,
)
from db.snapshots import SnapshotStore
from db.tables.base import stable_id, to_storage_time
from db.tables.business import (
    BalanceRow,
    BusinessEventRow,
    BusinessObjectRow,
    CustomerRow,
    DatasetImportRow,
    IngestionRunRow,
    InventoryPositionRow,
    ItemRow,
    ResourceRow,
    SourceFileRow,
    SupplierRow,
)
from domain.process.order_status import status_to_node
from domain.serialization import canonical_hash, canonical_json
from domain.snapshot.models import SnapshotMeta

# Children before parents so foreign keys never point at a deleted row.
BUSINESS_TABLES_CHILD_FIRST = (
    BusinessEventRow,
    BusinessObjectRow,
    InventoryPositionRow,
    BalanceRow,
    ResourceRow,
    ItemRow,
    CustomerRow,
    SupplierRow,
)


class CsvImporter:
    """Validate a CSV, stage it as an ingestion run, then commit its rows to the business tables."""

    def __init__(self, engine: Engine, *, source_system: str = "demo") -> None:
        self.engine = engine
        self.source_system = source_system

    def inspect_csv(self, path: str | Path) -> SourceInspection:
        return inspect_csv(path)

    def _stage(
        self,
        session: Session,
        path: Path,
        inspection: SourceInspection,
        report: ValidationReport,
        mapping_version: str,
        batch_id: str,
    ) -> IngestionRunRow:
        """Record one validated file as an ingestion run (its lineage), in the import's
        transaction: a failed import leaves no staging rows behind."""

        now = to_storage_time(datetime.now(UTC))
        source_file_id = stable_id("source-file", inspection.sha256)
        if session.get(SourceFileRow, source_file_id) is None:
            session.add(
                SourceFileRow(
                    id=source_file_id,
                    source_system=self.source_system,
                    file_name=path.name,
                    sha256=inspection.sha256,
                    row_count=inspection.row_count,
                    created_at=now,
                )
            )
            session.flush()  # the run below references it
        run = IngestionRunRow(
            id=stable_id(
                "ingestion-run",
                inspection.sha256,
                report.source_type,
                mapping_version,
                canonical_hash(report.rows),
                batch_id,
            ),
            source_file_id=source_file_id,
            source_type=report.source_type,
            mapping_version=mapping_version,
            validation_status="validated",
            validation_report=json.loads(canonical_json(report.model_dump(exclude={"rows"}))),
            staged_rows=json.loads(canonical_json(report.rows)),
            idempotency_key=None,
            created_at=now,
            committed_at=None,
        )
        session.add(run)
        session.flush()
        return run

    def import_dataset(
        self,
        files: Mapping[str, Path],
        *,
        mapping_version: str = "dataset-import-v1",
        field_mappings: Mapping[str, dict[str, str]] | None = None,
        default_data_origin: str = "source",
        default_business_timestamp: str | None = None,
        manifest: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Replace the whole business dataset with 8 CSV files, all or nothing.

        1. Every file is mapped and validated in memory; an invalid file returns
           ``imported: False`` with its issues. Then the files are checked against each other
           (known SKUs, customers and suppliers; order numbers unique across sales and
           purchases); a problem there raises ``ValueError``. Either way nothing is written.
        2. One transaction stages the 8 files, clears the business tables, commits every row
           with lineage and records the import (``manifest["dataset"]`` is its display name).
        """

        missing = [name for name in DATASET_FILE_ORDER if name not in files]
        unknown = sorted(set(files) - set(DATASET_FILE_ORDER))
        if missing or unknown:
            raise ValueError(
                f"a dataset needs exactly these files; missing={missing}, unknown={unknown}"
            )

        batch_id = str(uuid.uuid4())
        inspections: dict[str, SourceInspection] = {}
        validations: dict[str, ValidationReport] = {}
        report: dict[str, Any] = {}
        for name in DATASET_FILE_ORDER:
            inspection = inspect_csv(files[name])
            mapping = resolve_field_mapping(
                inspection.columns, name, (field_mappings or {}).get(name)
            )
            inspections[name] = inspection
            validations[name] = parse_and_validate(
                files[name],
                name,
                mapping_version,
                field_mapping=mapping,
                default_data_origin=default_data_origin,
                default_business_timestamp=default_business_timestamp,
            )
            report[name] = {
                "valid": validations[name].valid,
                "row_count": validations[name].row_count,
                "issues": [
                    issue.model_dump(mode="json") for issue in validations[name].issues[:20]
                ],
                "ignored_columns": sorted(set(inspection.columns) - set(mapping.values())),
            }
        if not all(item["valid"] for item in report.values()):
            return {"imported": False, "batch_id": batch_id, "files": report}
        rows = {name: validation.rows for name, validation in validations.items()}
        problems = [
            f"{name}.csv row {issue.row_number}: {issue.message}"
            for name, issues in cross_file_issues(rows).items()
            for issue in issues
        ]
        if problems:  # a ValueError, as before: the API answers 422 with this text
            more = f" (and {len(problems) - 5} more)" if len(problems) > 5 else ""
            raise ValueError("; ".join(problems[:5]) + more)

        with Session(self.engine) as session, session.begin():
            for table in BUSINESS_TABLES_CHILD_FIRST:
                session.execute(delete(table))
            for name in DATASET_FILE_ORDER:
                run = self._stage(
                    session,
                    Path(files[name]),
                    inspections[name],
                    validations[name],
                    mapping_version,
                    batch_id,
                )
                self._commit_run(session, run, f"dataset:{batch_id}:{name}")
            record = dict(manifest or {})
            session.add(
                DatasetImportRow(
                    id=batch_id,
                    dataset=str(record.get("dataset") or "Imported dataset"),
                    source_system=self.source_system,
                    manifest=json.loads(canonical_json(record)),
                    row_counts={name: item["row_count"] for name, item in report.items()},
                    imported_at=to_storage_time(datetime.now(UTC)),
                )
            )
        return {"imported": True, "batch_id": batch_id, "files": report}

    def _commit_run(self, session: Session, run: IngestionRunRow, idempotency_key: str) -> None:
        source = session.get(SourceFileRow, run.source_file_id)
        if source is None:
            raise RuntimeError("source file lineage is missing")
        now = datetime.now(UTC)
        for row in run.staged_rows:
            self._commit_row(session, run, source, row, now)
        run.idempotency_key = idempotency_key
        run.validation_status = "committed"
        run.committed_at = to_storage_time(now)

    def _lineage(
        self, run: IngestionRunRow, source: SourceFileRow, row: dict[str, Any], now: datetime
    ) -> dict[str, Any]:
        timestamp = (
            row.get("business_timestamp") or row.get("order_date") or row.get("effective_at")
        )
        if timestamp is None:
            timestamp = now
        if isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(timestamp)
        if not isinstance(timestamp, datetime) or timestamp.tzinfo is None:
            raise ValueError("lineage timestamp must be timezone-aware")
        return {
            "source_system": source.source_system,
            "source_file_id": source.id,
            "source_record_id": row["source_record_id"],
            "ingestion_run_id": run.id,
            "business_timestamp": to_storage_time(timestamp),
            "ingested_at": to_storage_time(now),
            "mapping_version": run.mapping_version,
            "validation_status": "valid",
            "data_origin": row["data_origin"],
        }

    def _commit_row(
        self,
        session: Session,
        run: IngestionRunRow,
        source: SourceFileRow,
        row: dict[str, Any],
        now: datetime,
    ) -> None:
        lineage = self._lineage(run, source, row, now)
        kind = run.source_type
        if kind == "customers":
            session.add(
                CustomerRow(
                    id=stable_id("customer", row["customer_number"]),
                    customer_number=row["customer_number"],
                    name=row["name"],
                    active=row["active"],
                    **lineage,
                )
            )
        elif kind == "suppliers":
            session.add(
                SupplierRow(
                    id=stable_id("supplier", row["supplier_number"]),
                    supplier_number=row["supplier_number"],
                    name=row["name"],
                    active=row["active"],
                    **lineage,
                )
            )
        elif kind == "items":
            session.add(
                ItemRow(
                    id=stable_id("item", row["sku"]),
                    sku=row["sku"],
                    name=row["name"],
                    standard_cost=Decimal(row["standard_cost"]),
                    list_price=Decimal(row["list_price"]),
                    reorder_point=Decimal(row["reorder_point"]),
                    active=row["active"],
                    **lineage,
                )
            )
        elif kind == "resources":
            session.add(
                ResourceRow(
                    id=stable_id("resource", row["resource_type"], row["node_id"]),
                    resource_type=row["resource_type"],
                    process_id=row["process_id"],
                    node_id=row["node_id"],
                    capacity_units=Decimal(row["capacity_units"]),
                    effective_at=to_storage_time(datetime.fromisoformat(row["effective_at"])),
                    **lineage,
                )
            )
        elif kind == "inventory":
            item_id = stable_id("item", row["sku"])  # references were checked before writing
            object_id = stable_id("inventory", row["sku"], row["warehouse"])
            session.add(
                InventoryPositionRow(
                    id=object_id,
                    item_id=item_id,
                    warehouse=row["warehouse"],
                    quantity=Decimal(row["quantity"]),
                    **lineage,
                )
            )
            self._add_event(
                session, run, source, row, now, object_id, "inventory", "inventory_opened"
            )
        elif kind == "opening_balances":
            object_id = stable_id("balance", row["account_code"])
            session.add(
                BalanceRow(
                    id=object_id,
                    account_code=row["account_code"],
                    amount=Decimal(row["amount"]),
                    currency=row["currency"],
                    **lineage,
                )
            )
            self._add_event(session, run, source, row, now, object_id, "balance", "balance_opened")
        elif kind in {"sales_orders", "purchase_orders"}:
            self._commit_order(session, run, source, row, now)
        else:
            raise ValueError(f"unsupported source type: {kind}")

    def _commit_order(
        self,
        session: Session,
        run: IngestionRunRow,
        source: SourceFileRow,
        row: dict[str, Any],
        now: datetime,
    ) -> None:
        is_sales = run.source_type == "sales_orders"
        object_type = "sales_order" if is_sales else "purchase_order"
        process_id = "order_to_cash" if is_sales else "procure_to_pay"
        price_field = "unit_price" if is_sales else "unit_cost"
        object_id = stable_id(object_type, row["order_number"])
        quantity = Decimal(row["quantity"])
        amount = quantity * Decimal(row[price_field])
        status = row["status"]  # validated against the status list
        node_map = status_to_node(is_sales=is_sales)
        session.add(
            BusinessObjectRow(
                id=object_id,
                object_number=row["order_number"],
                object_type=object_type,
                process_id=process_id,
                current_node_id=node_map[status],
                status=status,
                entered_node_at=to_storage_time(datetime.fromisoformat(row["order_date"])),
                amount=amount,
                quantity=quantity,
                priority=int(row["priority"]),
                state_type="actual",
                **self._lineage(run, source, row, now),
            )
        )
        self._add_event(
            session, run, source, row, now, object_id, object_type, f"{object_type}_imported"
        )

    def _add_event(
        self,
        session: Session,
        run: IngestionRunRow,
        source: SourceFileRow,
        row: dict[str, Any],
        now: datetime,
        object_id: str,
        object_type: str,
        event_type: str,
    ) -> None:
        event_id = stable_id("event", run.id, row["source_record_id"])
        session.add(
            BusinessEventRow(
                id=event_id,
                object_id=object_id,
                object_type=object_type,
                event_type=event_type,
                payload=row,
                state_type="actual",
                **self._lineage(run, source, row, now),
            )
        )


def cross_file_issues(
    rows: Mapping[str, Sequence[dict[str, Any]]],
) -> dict[str, list[ValidationIssue]]:
    """Problems between files: references to unknown SKUs, customers or suppliers, and order
    numbers used by both a sales and a purchase order (they share one business-object key)."""

    known = {
        "sku": ({str(r["sku"]) for r in rows["items"]}, "items"),
        "customer_number": ({str(r["customer_number"]) for r in rows["customers"]}, "customers"),
        "supplier_number": ({str(r["supplier_number"]) for r in rows["suppliers"]}, "suppliers"),
    }
    references = {
        "inventory": ("sku",),
        "sales_orders": ("customer_number", "sku"),
        "purchase_orders": ("supplier_number", "sku"),
    }
    issues: dict[str, list[ValidationIssue]] = {}
    for name, fields in references.items():
        for row_number, row in enumerate(rows[name], start=2):
            for field in fields:
                values, source = known[field]
                if str(row[field]) not in values:
                    issues.setdefault(name, []).append(
                        ValidationIssue(
                            row_number=row_number,
                            field=field,
                            code="UNKNOWN_REFERENCE",
                            message=f"{field} {row[field]!r} is not in {source}.csv",
                        )
                    )
    sales_rows = {str(r["order_number"]): n for n, r in enumerate(rows["sales_orders"], start=2)}
    for row_number, row in enumerate(rows["purchase_orders"], start=2):
        number = str(row["order_number"])
        if number in sales_rows:
            issues.setdefault("purchase_orders", []).append(
                ValidationIssue(
                    row_number=row_number,
                    field="order_number",
                    code="DUPLICATE_KEY",
                    message=(
                        f"order_number {number!r} is also used by sales_orders.csv row "
                        f"{sales_rows[number]}"
                    ),
                )
            )
    return issues


def dataset_files(data_dir: Path) -> dict[str, Path]:
    return {name: data_dir / f"{name}.csv" for name in DATASET_FILE_ORDER}


def read_source_manifest(data_dir: Path) -> dict[str, Any]:
    path = data_dir / "SOURCE_MANIFEST.json"
    return dict(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else {}


def import_demo_dataset(
    engine: Engine, data_dir: Path, *, source_system: str | None = None
) -> dict[str, Any]:
    """Replace the business tables with one of the bundled demo datasets."""

    manifest = read_source_manifest(data_dir)
    manifest.setdefault("dataset", data_dir.name)
    importer = CsvImporter(engine, source_system=source_system or f"dataset:{data_dir.name}")
    result = importer.import_dataset(
        dataset_files(data_dir),
        mapping_version="adventureworks-v1",
        default_business_timestamp=manifest.get("transform", {}).get("target_as_of"),
        manifest=manifest,
    )
    if not result["imported"]:
        raise ValueError(f"invalid demo dataset {data_dir}: {result['files']}")
    return result


def has_business_data(engine: Engine) -> bool:
    with Session(engine) as session:
        tables = (ItemRow, CustomerRow)
        return any(session.scalar(select(func.count()).select_from(t)) for t in tables)


def seed_dataset(
    engine: Engine,
    data_dir: Path,
    *,
    as_of: datetime | None = None,
    company_id: str = "SG-SME-001",
    source_system: str | None = None,
) -> SnapshotMeta:
    """First start: import ``data_dir`` if the database holds no data yet; then publish a snapshot.

    A database that already holds data (from any earlier import) is left as it is.
    """

    if not has_business_data(engine):
        import_demo_dataset(engine, data_dir, source_system=source_system)
    snapshots = SnapshotStore(engine)
    resolved_as_of = as_of if as_of is not None else snapshots.latest_business_timestamp()
    return snapshots.create_snapshot(resolved_as_of, company_id=company_id)
