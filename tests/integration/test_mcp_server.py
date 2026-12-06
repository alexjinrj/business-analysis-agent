"""WP4: the MCP server exposes registry tools through the shared ToolExecutor.

Uses the SDK's in-process client, so the full MCP protocol path (list_tools / call_tool)
is exercised without a subprocess.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path
from typing import Any

import anyio
import pytest
import sqlalchemy as sa
from mcp import Client

from api.context import DemoContext
from api.mcp_server import McpToolServer, build_mcp_server, select_tools
from api.runtime import build_executor
from api.settings import Settings
from db.ingest.importer import import_demo_dataset

DEMO_DIR = Path(__file__).parents[2] / "datasets/adventureworks_demo"
SKU, SUPPLIER = "TI-M823", "SPORTFA0001"


@pytest.fixture(scope="module")
def context(tmp_path_factory: pytest.TempPathFactory) -> Iterator[DemoContext]:
    db = tmp_path_factory.mktemp("mcp") / "state.db"
    ctx = DemoContext.bootstrap(
        Settings(db_path=db, host="127.0.0.1", host_port=0, demo_data_dir=DEMO_DIR)
    )
    yield ctx
    ctx.engine.dispose()


@pytest.fixture(scope="module")
def server(context: DemoContext) -> McpToolServer:
    return build_mcp_server(context, env={})


def _rows(context: DemoContext, sql: str, **params: Any) -> list[sa.Row[Any]]:
    with context.engine.connect() as conn:
        return list(conn.execute(sa.text(sql), params).all())


def _call(
    server: McpToolServer, name: str, arguments: dict[str, Any]
) -> tuple[Any, dict[str, Any]]:
    async def go() -> Any:
        async with Client(server.server) as client:
            return await client.call_tool(name, arguments)

    result = anyio.run(go)
    return result, json.loads(result.content[0].text)


def test_list_tools_comes_from_the_registry(server: McpToolServer) -> None:
    async def go() -> Any:
        async with Client(server.server) as client:
            return await client.list_tools()

    tools = {tool.name: tool for tool in anyio.run(go).tools}
    registry = server.executor.registry
    assert "inspect_snapshot" in tools and "propose_purchase_order" in tools
    # default exposure: core tools only, no activate_skill, never web_search
    assert not {"activate_skill", "web_search", "run_what_if_simulation"} & set(tools)
    for name, tool in tools.items():
        spec = registry.get(name)
        assert spec is not None and "core" in spec.skill_tags
        assert tool.input_schema == spec.input_schema  # no second hand-written definition
        assert spec.description in (tool.description or "")
    assert tools["inspect_snapshot"].annotations.read_only_hint is True
    assert "human approval" in (tools["propose_purchase_order"].description or "")


def test_read_tool_is_executed_guarded_and_audited(
    server: McpToolServer, context: DemoContext
) -> None:
    result, body = _call(server, "inspect_snapshot", {})
    assert result.is_error is False
    assert body["status"] == "ok"
    assert body["snapshot_id"] == context.base_manifest().snapshot_id
    assert body["_data_trust"] == "untrusted_fact_only"  # guard_tool_payload applied
    audit = _rows(
        context,
        "SELECT channel, status FROM tool_call_audit WHERE tool_call_id = :id",
        id=body["tool_call_id"],
    )
    assert [tuple(row) for row in audit] == [("mcp", "ok")]


def test_act_tool_only_files_an_approval_request(
    server: McpToolServer, context: DemoContext
) -> None:
    drafts_before = _rows(context, "SELECT count(*) FROM purchase_order_drafts")[0][0]
    result, body = _call(
        server,
        "propose_purchase_order",
        {"supplier_number": SUPPLIER, "sku": SKU, "quantity": 40, "reason": "Low stock."},
    )
    assert result.is_error is False
    assert body["status"] == "pending_approval"
    assert body["approval_id"]
    assert "NOT executed" in body["note"]
    request = _rows(
        context,
        "SELECT channel, status FROM approval_requests WHERE id = :id",
        id=body["approval_id"],
    )
    assert [tuple(row) for row in request] == [("mcp", "pending")]
    assert _rows(context, "SELECT count(*) FROM purchase_order_drafts")[0][0] == drafts_before
    audit = _rows(
        context,
        "SELECT channel, status FROM tool_call_audit WHERE tool_call_id = :id",
        id=body["tool_call_id"],
    )
    assert [tuple(row) for row in audit] == [("mcp", "pending_approval")]


def test_out_of_scope_id_is_rejected(server: McpToolServer, context: DemoContext) -> None:
    latest = context.snapshots.latest_business_timestamp()
    other = context.snapshots.create_snapshot(latest - timedelta(days=1))
    foreign = context.simulations.create_session(other.snapshot_id, name="Other snapshot")
    result, body = _call(
        server,
        "get_simulation_session",
        {"simulation_session_id": foreign.simulation_session_id},
    )
    assert result.is_error is True
    assert body["error_code"] == "SCOPE_REJECTED"
    assert "Other snapshot" not in result.content[0].text
    audit = _rows(
        context,
        "SELECT channel, error_code FROM tool_call_audit WHERE tool_call_id = :id",
        id=body["tool_call_id"],
    )
    assert [tuple(row) for row in audit] == [("mcp", "SCOPE_REJECTED")]


def test_tool_outside_the_allowlist_is_refused_and_audited(
    server: McpToolServer, context: DemoContext
) -> None:
    result, body = _call(server, "run_what_if_simulation", {})
    assert result.is_error is True
    assert body["error_code"] == "UNKNOWN_TOOL"
    audit = _rows(
        context,
        "SELECT channel FROM tool_call_audit "
        "WHERE tool_name = 'run_what_if_simulation' AND error_code = 'UNKNOWN_TOOL'",
    )
    assert [tuple(row) for row in audit] == [("mcp",)]


def test_allowlist_env(context: DemoContext) -> None:
    executor = build_executor(context)
    chosen = select_tools(
        executor, {"BC_MCP_TOOLS": "inspect_snapshot, run_what_if_simulation"}
    )
    assert [spec.name for spec in chosen] == ["inspect_snapshot", "run_what_if_simulation"]
    server = McpToolServer(context, executor, chosen)
    assert server.active_skills == ["core", "scenario-simulation"]
    with pytest.raises(ValueError, match="unknown tools"):
        select_tools(executor, {"BC_MCP_TOOLS": "inspect_snapshot,no_such_tool"})


def test_mcp_follows_an_import_made_by_another_process(tmp_path: Path) -> None:
    settings = Settings(db_path=tmp_path / "s.db", host="127.0.0.1", host_port=0,
                        demo_data_dir=DEMO_DIR)
    mcp_side = DemoContext.bootstrap(settings)
    web_side = DemoContext.bootstrap(settings)  # same database, another "process"
    before = mcp_side.base_snapshot_id
    import_demo_dataset(web_side.engine, DEMO_DIR.parent / "northwind_mini")
    web_side.refresh_base_snapshot()
    server = build_mcp_server(mcp_side, env={})
    _, body = _call(server, "inspect_snapshot", {})
    assert body["snapshot_id"] == web_side.base_snapshot_id != before


def test_each_client_session_gets_its_own_ids(server: McpToolServer) -> None:
    class _Ctx:
        def __init__(self) -> None:
            self.session = type("ClientSession", (), {})()

    first, second = _Ctx(), _Ctx()
    a, b = server._session(first), server._session(second)  # type: ignore[arg-type]
    assert a.conversation_id != b.conversation_id
    assert server._session(first) is a  # type: ignore[arg-type]
    del first
    import gc

    gc.collect()
    assert len(server._sessions) <= 1  # the closed session's entry is gone


def test_snapshot_time_is_read_inside_the_snapshot_transaction(context: DemoContext) -> None:
    latest = context.snapshots.latest_business_timestamp()
    by_default = context.snapshots.create_snapshot()  # as of: resolved in its own transaction
    assert by_default.snapshot_id == context.snapshots.create_snapshot(latest).snapshot_id


def test_following_an_import_waits_for_an_import_in_this_process(context: DemoContext) -> None:
    from concurrent.futures import ThreadPoolExecutor, wait

    with ThreadPoolExecutor(1) as pool:
        with context.import_lock:
            pending = pool.submit(context.follow_latest_import)
            done, _ = wait([pending], timeout=0.3)
            assert not done  # blocked while the import holds the lock
        assert pending.result(timeout=10) == context.base_snapshot_id
