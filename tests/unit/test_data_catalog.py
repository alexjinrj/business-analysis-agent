from __future__ import annotations

from decimal import Decimal
from functools import cache
from pathlib import Path

import pytest

from domain.analytics.catalog import DATASET_NAMES, DATASETS, RELATIONS, DatasetSource
from domain.analytics.query import DatasetQuery, run_query
from domain.process.catalog import load_runtime_process_catalog

DATA_ROOT = Path(__file__).parents[2] / "datasets"


@cache
def _source(dataset: str) -> DatasetSource:
    from db.engine import create_schema, make_engine
    from db.ingest.importer import seed_dataset
    from db.snapshots import SnapshotStore

    engine = make_engine()
    create_schema(engine)
    meta = seed_dataset(engine, DATA_ROOT / dataset)
    return DatasetSource(
        SnapshotStore(engine).load_snapshot(meta.snapshot_id), load_runtime_process_catalog()
    )


@pytest.mark.parametrize("dataset", ["adventureworks_demo", "synthetic_sme", "northwind_mini"])
def test_declared_columns_match_real_rows(dataset: str) -> None:
    source = _source(dataset)
    for name in DATASET_NAMES:
        rows = source.rows(name)
        assert rows, f"{name} is empty"
        declared = set(DATASETS[name].column_names)
        for row in rows:
            assert set(row) == declared, f"{name}: {set(row) ^ declared}"


def test_relations_point_at_unique_existing_keys() -> None:
    source = _source("adventureworks_demo")
    for relation in RELATIONS:
        assert relation.field in DATASETS[relation.dataset].column_names
        targets = [row[relation.target_field] for row in source.rows(relation.target)]
        assert len(targets) == len(set(targets)), f"{relation.target}.{relation.target_field}"


def test_process_orders_agree_with_canonical_tables() -> None:
    source = _source("adventureworks_demo")
    orders = source.rows("process_orders")
    sales = source.rows("sales_orders")
    assert len(orders) == len(sales) + len(source.rows("purchase_orders"))
    overdue = run_query(
        DatasetQuery(table="process_orders", filters=[{"field": "overdue", "value": True}]),
        source,
    )
    assert overdue["matched_count"] == 20  # same number as the dashboard headline


def test_expand_group_and_metrics() -> None:
    source = _source("adventureworks_demo")
    result = run_query(
        DatasetQuery(
            table="sales_orders",
            expand=["sku"],
            group_by="items.name",
            metrics=[{"op": "sum", "field": "amount"}, {"op": "max", "field": "quantity"}],
            sort_by="sum_amount",
            limit=3,
        ),
        source,
    )
    groups = result["groups"]
    assert [set(g) for g in groups] == [{"items.name", "count", "sum_amount", "max_quantity"}] * 3
    assert groups[0]["sum_amount"] >= groups[1]["sum_amount"] >= groups[2]["sum_amount"]
    assert result["totals"]["count"] == 500
    assert (
        sum(
            g["count"]
            for g in run_query(
                DatasetQuery(table="sales_orders", expand=["sku"], group_by="items.name", limit=50),
                source,
            )["groups"]
        )
        <= 500
    )


def test_time_grain_buckets_by_month_in_order() -> None:
    result = run_query(
        DatasetQuery(table="sales_orders", group_by="order_date", time_grain="month"),
        _source("adventureworks_demo"),
    )
    months = [g["order_date"] for g in result["groups"]]
    assert months == sorted(months)
    assert sum(g["count"] for g in result["groups"]) == 500
    assert (
        sum((g["sum_amount"] for g in result["groups"]), Decimal())
        == result["totals"]["sum_amount"]
    )


def test_unknown_field_lists_allowed_fields() -> None:
    with pytest.raises(ValueError, match="allowed="):
        run_query(
            DatasetQuery(table="items", filters=[{"field": "price", "value": 1}]),
            _source("adventureworks_demo"),
        )
    with pytest.raises(ValueError, match="no relation"):
        run_query(DatasetQuery(table="items", expand=["name"]), _source("adventureworks_demo"))


@pytest.mark.parametrize(
    ("actual", "op", "value", "expected"),
    [
        (Decimal("10.00"), "eq", 10, True),
        ("10.00", "eq", "10", True),
        (Decimal("10.00"), "in", [5, 10], True),
        (Decimal("10.00"), "ne", 10, False),
        ("007", "eq", "7", False),  # codes stay text
        ("WB-H098", "eq", "wb-h098", True),
        (None, "lte", "10", False),  # empty is not "below" anything
        ("", "gte", "0", False),
        (Decimal("3"), "lte", "10", True),
    ],
)
def test_filter_compares_numbers_as_numbers(
    actual: object, op: str, value: object, expected: bool
) -> None:
    from domain.analytics.query import RecordFilter, _matches

    assert _matches({"x": actual}, RecordFilter(field="x", op=op, value=value)) is expected


@pytest.mark.parametrize("descending", [True, False])
def test_empty_values_sort_last_in_both_directions(descending: bool) -> None:
    from domain.analytics.query import _sorted

    rows = [{"v": None}, {"v": Decimal("2")}, {"v": ""}, {"v": Decimal("5")}]
    ordered = [row["v"] for row in _sorted(rows, lambda r: r["v"], descending)]
    numbers = [Decimal("5"), Decimal("2")] if descending else [Decimal("2"), Decimal("5")]
    assert ordered[:2] == numbers
    assert all(v in (None, "") for v in ordered[2:])


@pytest.mark.parametrize(
    ("actual", "op", "value", "expected"),
    [
        # 00:30 +08:00 is 16:30 UTC the day before: earlier than 20:00 UTC
        ("2026-09-13T00:30:00+08:00", "gte", "2026-09-12T20:00:00Z", False),
        ("2026-09-13T00:30:00+08:00", "lte", "2026-09-12T20:00:00Z", True),
        # a bare date is the row's own business date
        ("2026-09-13T00:30:00+08:00", "gte", "2026-09-13", True),
        ("2026-09-13T00:30:00+08:00", "lte", "2026-09-12", False),
    ],
)
def test_dates_compare_as_instants_across_time_zones(
    actual: str, op: str, value: str, expected: bool
) -> None:
    from domain.analytics.query import RecordFilter, _matches

    assert _matches({"d": actual}, RecordFilter(field="d", op=op, value=value)) is expected


def test_mixed_time_zones_sort_by_instant() -> None:
    from domain.analytics.query import _sorted

    rows = [{"d": "2026-09-13T00:30:00+08:00"}, {"d": "2026-09-12T20:00:00Z"}]
    assert [r["d"] for r in _sorted(rows, lambda r: r["d"], False)] == [
        "2026-09-13T00:30:00+08:00",  # 16:30 UTC on the 12th
        "2026-09-12T20:00:00Z",
    ]


@pytest.mark.parametrize(
    ("op", "value", "expected"),
    [
        ("eq", "2026-09-12T16:30:00Z", True),  # the same instant written in UTC
        ("ne", "2026-09-12T16:30:00Z", False),
        ("in", ["2026-09-01T00:00:00Z", "2026-09-12T16:30:00+00:00"], True),
        ("eq", "2026-09-13", True),  # a bare date: the row's own business date
        ("eq", "2026-09-12", False),
        ("eq", "2026-09-12T17:30:00Z", False),
    ],
)
def test_equality_on_dates_compares_instants(op: str, value: object, expected: bool) -> None:
    from domain.analytics.query import RecordFilter, _matches

    row = {"d": "2026-09-13T00:30:00+08:00"}
    assert _matches(row, RecordFilter(field="d", op=op, value=value)) is expected


def test_nan_and_infinity_text_are_not_numbers() -> None:
    from domain.analytics.query import RecordFilter, _matches, _sorted

    rows = [{"n": "Nan"}, {"n": "Infinity"}, {"n": 3}, {"n": "Bob"}]
    ordered = [r["n"] for r in _sorted(rows, lambda r: r["n"], False)]
    assert ordered == [3, "Bob", "Infinity", "Nan"]  # numbers first, then text
    assert _matches({"n": 5}, RecordFilter(field="n", op="gte", value="NaN")) is False


def test_a_metric_other_than_count_needs_a_field() -> None:
    from pydantic import ValidationError

    from domain.analytics.query import Metric

    with pytest.raises(ValidationError, match="needs a numeric field"):
        Metric(op="sum")
    assert Metric(op="count").label == "count"
