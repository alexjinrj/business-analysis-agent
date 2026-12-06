# Architecture

Read the [README](../README.md) first for what the app does and the source layout. This page
covers how a request flows, where each number comes from, and the agent's internals.

## 1. Startup

1. `uv run app serve` (`cli/main.py`) loads `.env` and starts `uvicorn api.main:app`.
2. `api/app.py:create_app()` runs a lifespan that:
   - builds `DemoContext` (`api/context.py`): SQLite engine (WAL, `busy_timeout=5000`), schema,
     seeds the demo dataset if the DB is empty, loads the two process YAMLs, and publishes the
     first `DataSnapshot`;
   - builds one `AgentRuntime` (`api/runtime.py`): `build_registry` (`activate_skill`, the
     snapshot, simulation and purchase-order tools, `web_search` when configured) and
     `build_executor` (the one `ToolExecutor`, wired to `db/agent_store.AgentStore` for scope
     checks and audit and to `db/approval_store.ApprovalStore` for approval requests), plus the
     LLM client from env;
   - keeps an `ApprovalStore` on `app.state.approvals` for the approvals API;
   - optionally probes the LLM `/models` endpoint;
   - on shutdown, closes the LLM HTTP clients.

## 2. State model: database → snapshot → readers

```text
                     WRITE SIDE (only these change business data)
8 CSV files ──► db/ingest: csv_validation ──► CsvImporter.import_dataset
                (all validated first; replaced in one transaction, or nothing)
                                                              ▼
                       SQLite business tables  (= the company's current state)
                                                              │
                              DemoContext.refresh_base_snapshot() → SnapshotStore.create_snapshot
                                                              ▼
                       DataSnapshot  (frozen copy, content-hashed, stored by ID)
                                                              │
                     READ SIDE (gets a snapshot, never a database handle)
         ┌─────────────────┬──────────────────┬───────────────┴───────────┐
         ▼                 ▼                  ▼                           ▼
   dashboard / tables  operation model   simulation engine      AI tools via load_snapshot(id)
```

| Layer | What it is | Who writes it |
| :--- | :--- | :--- |
| Business tables (`db/tables/business.py`) | Customers, items, stock, orders… the real state, plus `dataset_imports` (which dataset is loaded, so the label survives a restart) | Dataset import only |
| Snapshots (`state_snapshots`, `snapshot_records`) | Frozen copies, one per publish; old ones stay readable so an agent run or a simulation session can still point at the data it used | `db/snapshots.SnapshotStore.create_snapshot` |
| Side records (`db/tables/simulation.py`, `agent.py`, `approvals.py`) | Simulation sessions/runs/results, agent runs, tool-call audit (hash-chained), approval requests, purchase-order drafts | Operating Model (What-if), AI runtime, approval service |

Rules that keep this true:

- After an import, `api/routes/data.py` calls `refresh_base_snapshot()`. New page loads and new
  AI turns read the new snapshot; an AI turn already running keeps its own `snapshot_id`.
- The AI runtime is given `DemoContext.load_snapshot`, a read-only function. `agent/` may not
  import `db.ingest`, `db.tables`, `db.engine`, `db.snapshots` or `sqlalchemy` (architecture test).
- Simulations receive the `DataSnapshot` object. Inside, `domain/simulation/state.py` copies it
  into a mutable `SimulationState` working copy, so the run can change that freely. After the run
  the snapshot is hashed again (`snapshot_fingerprint`), and `actual_state_unchanged` reports
  whether it is still identical.
- An approved `act` call writes only side records (an approval request's result and a
  purchase-order draft), through a function injected into the tool, never a database handle.
- There is no row editing and there are no custom tables. Data changes only by importing a whole
  dataset again; "what if" changes happen only inside a simulation's working copy.

## 3. Where each number comes from

| Number | Defined in | Used by |
| :--- | :--- | :--- |
| Table rows (8 canonical tables) | `domain/snapshot/tables.build_tables` | Data & BI tables, dashboard, `query_snapshot_records` |
| What the AI can query: datasets, column meanings, relations | `domain/analytics/catalog.py` (+ `query.py` to run a query) | `describe_tables`, `query_snapshot_records` |
| Order value, backlog, overdue, fulfilment rate | `domain/analytics/metrics.sales_summary` | Dashboard headline, `inspect_snapshot` |
| Reorder candidates / stock risk | `domain/analytics/metrics.inventory_risk` | Dashboard, `inspect_snapshot` |
| Queues, blocked orders, drain hours, resource load | `domain/analytics/operation_model.OperationModel` | Operating Model page, `inspect_snapshot`, the 4 `process_*`/`resource_pools`/`stock_positions` AI datasets |
| Why a step is stuck (ranked causes) | `domain/analytics/diagnosis.diagnose` | `diagnose_bottleneck` |
| What a scenario can change, current values | `domain/simulation/levers.simulation_levers` | `GET /api/v1/simulation/levers`, `list_simulation_levers` |
| Simulation deltas | `domain/simulation/engine.run_simulation` | Operations What-if, `run_what_if_simulation` |

In `query.py`, date filters (`eq`, `ne`, `in`, `gte`, `lte`) compare moments, not text. A
date-only value such as `2026-09-30` is compared with each row's date in the row's own time
zone; a value with a time is compared as an instant in UTC. Sorting by a date column also
orders by instant.

If the assistant and the UI ever disagree on a number, the bug is in one of these modules,
not in the caller.

**How a simulation starts from the snapshot** (`domain/simulation/engine.py`):

- Every order with work left runs (each process's `active_statuses`), starting from
  `resume_activity`. Statuses that mean the order's step is finished (`approved`, `shipped`,
  `received`, `invoiced`; listed in `domain/process/order_status.py`) continue with the next
  step, and the order is moved to that step's queue. Any other status means the step is
  still to do (`open` at receive_order, `backlog` at allocate_inventory). Nothing already in
  the data (shipments, receipts, invoices) is applied twice.
- Orders start in the operating model's stock-gate order (priority, then time at the step),
  and orders arriving at the same moment start highest priority first. When stock arrives,
  waiting orders are served by priority, then by how long they waited.
- Stock is counted in exact 0.0001 units (no floating point); CSV quantities and scenario
  quantities with more decimal places are rejected at input. Orders already past
  allocation hold their stock as reserved; if they hold more than is on hand, the run
  stops with an "inconsistent data" error. The reservation is part of the day-0
  checkpoint's changes, so every checkpoint replays from the snapshot.
- Stock is one position per SKU, summed over warehouses, as in the operating model.
  The operating model subtracts the same reservations: its stock gates, the stock
  summary (`reserved`, `available`, `net_after_queue`) and the bottleneck diagnosis's
  shortfall all count only free stock.
- An expedited or delayed delivery (a supplier delivery event) wakes the waiting receipt,
  which then arrives at the new time rather than the old one.
- Two identical run requests at the same time simulate once and store one run.
- Scenario events dated day 0 (replenishment, supplier delay, capacity change) take effect
  before any order moves. A capacity cut that would leave fewer than one worker, counting
  cuts still waiting for busy workers, stops the run with an error.
- A session always runs on the snapshot it was created from, also after a newer dataset is
  imported; a comparison needs two sessions of the same snapshot, run with the same
  horizon and random seed (otherwise `422`).
- `average_waiting_hours` is the time orders spend waiting for stock or for a free worker,
  averaged over every order in the cycle; an order still waiting at the end of the run counts
  up to the end. Time being worked on is not waiting. `average_cycle_hours` is the start to
  completion time of the orders that finished.
- Runs use the process definitions the app loaded (`BC_CONFIG_DIR`). A run is deterministic
  in its inputs; `SimulationService` keeps recent results in memory, so repeating a run or
  comparing again does not simulate twice.

## 4. HTTP API

| Router | Endpoints |
| :--- | :--- |
| `routes/data.py` | `GET /api/overview`, `/api/processes`, `/api/v1/operation-model`, `/api/snapshot`; `GET /api/v1/data/` `tables`, `schemas`, `tables/{id}/template`; `POST /api/v1/data/import` (8 CSV files), `POST /api/v1/data/import/demo` |
| `routes/simulation.py` | `GET /api/v1/simulation/levers`; `POST /api/sessions`, `GET /api/sessions/{id}`, `POST /api/sessions/{id}/events` (staff, step duration, process parameter, supplier delivery, stock arrival, new order), `/events/preset`, `/fork`, `/run`, `POST /api/compare`, `GET /api/simulation/runs/{id}` (a stored run's trace and accounting entries, read without simulating again) |
| `routes/agent.py` | `POST /api/assistant`, `POST /api/assistant/stream` (SSE; adds an `approval_required` event), `GET /api/assistant/runs/{id}`, `GET /api/assistant/status` |
| `routes/approvals.py` | `GET /api/v1/approvals[?status=]`, `GET /api/v1/approvals/{id}` (with `snapshot_changed` and any drafts), `POST /api/v1/approvals/{id}/decision` (localhost or `X-Upload-Token`), `GET /api/v1/purchase-order-drafts`, `GET /api/v1/purchase-order-drafts.csv` |

Run payloads only gain fields: `approvals` on a run, `approval_id`/`approval_status` on
evidence, and an `audit_integrity` guardrail check.

Other entry points use the same `build_executor`: `uv run app eval` (`src/evals/`,
`channel="eval"`) and `uv run app mcp` (`api/mcp_server.py`, `channel="mcp"`; see
[MCP.md](MCP.md)). The web chat records `channel="web"`, the JSON API `"api"`.

## 5. Agent internals (`src/agent/`)

```text
runtime.py          AgentRuntime: per-conversation lock, global concurrency cap, run()/stream()
state.py            AgentTurnState (in-turn), TurnRecord + EvidenceDigest (cross-turn)
core/graph.py       the LangGraph loop (diagram in the module docstring)
core/llm.py         OpenAI-compatible client, fallback client, streaming with stream_reset
tools/contracts.py  ToolSpec, ToolExecutionContext, RuntimeToolResult
tools/registry.py   which tools are visible given the active skills
tools/executor.py   one call → one audited result; error codes the model can act on;
                    approval requests for act tools; execute_approved after a decision
tools/approvals.py  argument hashing, ApprovalSink protocol, approval TTL
tools/reference/    the business tools: snapshot, diagnosis, simulation, purchase order, web
                    (the only agent code that imports domain)
skills/             SKILL.md files + activate_skill
guardrails/         input_guard, topic_guard (off-topic: regex + embeddings), tool_guard,
                    output_guard, observability
memory/store.py     digest extraction and history assembly within a character budget
```

**Turn budget** (`guardrails/input_guard.RuntimeLimits`): 10 model rounds, 24 tool calls,
150 s (soft), 120k context characters, 24k characters per tool result. Running out of rounds,
tool calls or time, or an empty model answer (a reasoning model that spent its whole output
budget thinking), does not fail the turn: `call_model` makes one more call with no tools and
`WRAP_UP_PROMPT`, so the user always gets an answer from the evidence gathered so far.

**Streaming and cancellation.** `stream()` runs the graph in a worker thread. `bind_turn_io`
attaches an event sink (tokens, `tool_start`, `tool_result`, `stream_reset`) and a cancel flag
for that thread. When the browser disconnects, the flag is set and the loop stops before the
next model call or tool batch.

**Fallback.** If the primary LLM fails before emitting any token, the fallback model answers
silently. If it fails mid-answer, a `stream_reset` event tells the frontend to clear the
partial bubble first.

**Concurrency.** A second request on the same `conversation_id` while one is running gets
HTTP 409; up to 4 different conversations run in parallel.

## 6. Tool execution and approval

Every tool call, from any channel, goes through `ToolExecutor.execute_one`:

```text
parse → authorize (registered, skill active, access mode allowed)
      → validate (pydantic) → scope check (snapshot / session / run IDs)
      → read / simulate: run the handler            → audit row
      → act:             preview against snapshot   → audit row (fail closed) → approval request
```

Access modes are `read`, `simulate` and `act`. The registry refuses an `act` tool without
`requires_approval` and a `preview`. After an approval request in a turn, the graph removes
`act` tools from later rounds, so a turn files at most one request. The output guard's
`approval_honesty` check blocks a reply that claims a pending action already happened.
The chat graph passes the user's message to the preview as `ctx.user_request` (never
audited). `propose_purchase_order` uses it to reject a quantity that differs from one the
user stated, so the model cannot quietly change what was asked.

```text
                   ┌──────── reject ────────► rejected
                   │
  model call ──► pending ── approve ──► approved ──execute_approved──► executed
                   │                                       └─ fails ─► failed
                   └──── TTL passes ───────► expired
```

`ApprovalService.decide` (`api/approval_service.py`) claims the decision with a conditional
UPDATE (`WHERE status = 'pending' AND expires_at > now`), so exactly one caller wins and a
repeat returns `already_decided`. It records the decision as an audit row (`approved` or
`rejected`). On approval, `execute_approved` checks that the stored arguments still hash
(SHA-256 of canonical JSON) to the approved value (`ARGUMENTS_MISMATCH` otherwise). It then
re-runs the scope check and the preview against the current snapshot, runs the handler with
`ctx.approval_id` set, and records the result. Request, decision and execution rows share
the `approval_id`. If the audit log cannot be written, the act is not executed.

Approving also takes an execution lease in the same update (`execution_owner`,
`execution_lease_until`, two minutes). If the process stops after the approval but before its
result is recorded, the request stays `approved` with no result. Once the lease has lapsed it
is resumed the next time someone decides it (the response then carries `resumed: true`) and
when the app starts. The lease is in the database, so two processes never execute the same
request at once, and only the lease holder can record the result. Filing the purchase-order
draft is idempotent per `approval_id` (checked and inserted under SQLite's write lock), so a
resumed run never creates a second draft. Within one process, decisions on the same request run one
after another, so a concurrent repeat returns the finished outcome. At startup, a request
whose resume fails is recorded as `failed` and logged, and the others are still resumed.

## 7. Audit log

`tool_call_audit` has one row per call. `id` is server-generated; the model's
`tool_call_id` is only a column, so repeated IDs no longer collide. Each row records
`channel`, `conversation_id`, `agent_run_id`, `approval_id`, hashes of the arguments and the
result, status and duration. Argument values are never logged.

Rows form a hash chain. `seq` is a unique, gap-free counter, `prev_hash` is the previous row's
`row_hash`, and `row_hash` is SHA-256 over the row's fields and `prev_hash`. Writes are
serialized by a process lock and the unique index on `seq`. `uv run app audit verify`
recomputes the chain and names the first row that was changed, removed or reordered. Older
databases are upgraded in place, and their rows are chained in their original order.

If an audit write fails, `read` and `simulate` results are still returned, marked
`audit_integrity: degraded`. That raises an `audit_write_failed` security event and an
`audit_integrity` guardrail warning. `act` calls fail closed with `AUDIT_UNAVAILABLE`.

## 8. Guardrail status

`finalize_guardrails` combines the checks by severity:
`blocked` > `warning` (or `flagged`) > `passed` > `not_evaluated`. Numerical grounding flags
numbers in the answer that are not in the evidence; it does not block the answer, it sets the
status to `warning`, and the chat shows a notice.
