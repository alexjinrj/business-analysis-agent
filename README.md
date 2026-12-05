# Alex: Business Analysis Agent

Alex is a business analysis workspace for a small trading company. You import the company's
data (sales and purchase orders, stock, items, customers, suppliers, staff and opening
balances), and Alex gives you three views of it:

- **Data & BI**: key metrics, trends and the imported tables.
- **Operating Model**: a live map of the business processes showing where work is stuck, with
  "what if" simulations drawn directly on the map.
- **AI Insights**: an assistant that answers business questions. Every number it gives comes from
  the same data and calculations the pages use, with links to the evidence.

Alex never changes the imported data. Analysis, simulations and the AI all read a frozen copy
of it.

## Features

### 01 · Data & BI

- **Six key metrics**: sales, gross margin, inventory turnover (with days on hand), fulfilment
  rate, open backlog (with overdue orders) and cash (with working capital). Hover a tile to see
  how it is calculated.
- **Trend charts**: sales and gross profit over time, orders placed by current status, and the
  top SKUs by sales with their margins. The charts show one point per day, week or month,
  depending on how long a period the data covers. Hover any chart for exact values.
- **Data preview**: browse, search and filter the 8 imported tables, and export any of them as CSV.
- **Dataset import**: import all 8 CSV files together. Alex checks every file first, then
  replaces all the data at once; if any file is invalid, nothing changes. Three demo datasets
  can also be loaded with one click.

### 02 · Operating Model

- **Process flow map**: Order-to-Cash and Procure-to-Pay drawn as connected steps. Each step
  shows its queue, blocked orders, staff and workload status, and the biggest bottleneck is
  highlighted.
- **Shared resources**: the staff pools and the shared inventory pool sit on the map, linked to
  the steps that use them (receiving goods restocks inventory; allocation and shipping take
  stock out of it).
- **Locate an order**: search an order number to see which step it is on.
- **What-if mode**: change staff, step durations or process parameters (for example, payment
  terms) directly on the map, then simulate. Alex runs a baseline and the changed scenario on
  the same data and random seed, then shows how each key number changes, the before and after
  value on each step, and a day-by-day replay. A trace of every simulated event and its
  accounting entries is available for audit.

### 03 · AI Insights

- **Streaming answers**: tool calls appear as they run, and evidence cards link back to the
  table rows or map steps behind each number.
- **Tools** over the same data and metric definitions as the pages:

  | Tool | What it does |
  | :--- | :--- |
  | `inspect_snapshot` | Headline metrics, including margin, turnover and bottlenecks |
  | `describe_tables` | The data catalog: tables, columns, meanings and relations |
  | `query_snapshot_records` | A structured, read-only query: filter, join, group by period, aggregate, sort |
  | `diagnose_bottleneck` | Why a step is stuck, with ranked causes and numbers (stock shortage, staff capacity, overdue orders) |
  | `list_simulation_levers` / `run_what_if_simulation` | Test up to 8 changes at once against a baseline |
  | `web_search` | Optional public web search (Tavily), cited and marked as external |

- **Guardrails**:
  - blocks prompt-injection attempts and off-topic requests (keyword rules first, then an
    optional embedding similarity check);
  - treats data returned by tools as untrusted;
  - checks that every number in an answer appears in the evidence.
- **Always answers**: if the assistant runs out of steps, tool calls or time, it still gives a
  final answer from the evidence it has collected.
- **Connection light**: the sidebar shows whether the AI model is connected. Click it to test the
  connection again.

## How it works

```text
 CSV files ──► db/ingest/ (validate) ──► SQLite ──► db/snapshots ──► frozen DataSnapshot
                                                            │
             ┌──────────────────────┬───────────────────────┼─────────────────────────┐
             ▼                      ▼                       ▼                         ▼
   domain/snapshot/         domain/analytics/        domain/simulation/       agent/ (LangGraph)
   (8 tables)               (operating model,        (SimPy what-if runs)     read-only tools over
                             metrics, diagnosis)                              the same snapshot
             │                      │                       │                         │
             └──────────────────────┴───────────┬───────────┴─────────────────────────┘
                                                ▼
                                api/ (FastAPI) ──► frontend/ (3 pages)
```

The rule everything follows: **the database is the company's state; everything else reads a
frozen snapshot of it.**

- **One write path.** Only a whole-dataset import writes the business tables. Each import
  publishes a new snapshot.
- **Simulations work on a copy.** Real data never changes.
- **The AI gets read access only.** Its tools receive a function that loads a snapshot, nothing
  else. `tests/unit/test_architecture_boundaries.py` fails if the agent code imports anything
  that writes to the database.
- **One set of definitions.** Every metric is computed in one place, `domain/analytics/`. The
  pages and the AI both call it, so the AI quotes the same numbers the user sees.

## Run it

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). Node.js is needed only for the
frontend tests.

```bash
uv sync --locked --all-groups
cp .env.example .env        # optional: add an LLM key to enable AI Insights
uv run app serve            # http://127.0.0.1:8000
```

Data & BI and Operating Model work without an LLM key. The app starts with the AdventureWorks
demo dataset loaded.

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL` | unset / OpenAI / `gpt-4o-mini` | Any OpenAI-compatible chat endpoint |
| `OPENAI_FALLBACK_MODEL`, `OPENAI_FALLBACK_BASE_URL`, `OPENAI_FALLBACK_API_KEY` | unset | Used automatically if the primary model fails |
| `LLM_MAX_OUTPUT_TOKENS` | `8192` | Output budget per model call, including a reasoning model's hidden thinking |
| `EMBEDDING_API_KEY`, `EMBEDDING_BASE_URL`, `EMBEDDING_MODEL` | unset | Semantic check for off-topic questions; keyword rules only when unset |
| `TOPIC_GUARD_MARGIN` | `0.04` | How much closer a question must be to off-topic examples to be blocked |
| `TAVILY_API_KEY` | unset | Enables the `web_search` tool |
| `BC_DB_PATH`, `BC_DEMO_DATA_DIR` | `.local/state.db`, `datasets/adventureworks_demo` | Database file and initial dataset |
| `BC_VALIDATE_LLM_ON_STARTUP` | `1` | Check the LLM connection once at startup |
| `BC_UPLOAD_TOKEN` | unset | If set, imports require an `X-Upload-Token` header; if unset, imports are allowed only on localhost |

## Demo datasets

| Dataset | Size | Source |
| :--- | :--- | :--- |
| `adventureworks_demo` | 500 sales orders, 40 SKUs | Microsoft AdventureWorks sample data (MIT) |
| `northwind_mini` | 9 sales orders | Microsoft Northwind sample data (MIT) |
| `synthetic_sme` | 12 sales orders | Synthetic data for a hardware distributor |

To import your own data, see [docs/DATA_IMPORT.md](docs/DATA_IMPORT.md). It lists the 8 files
and the columns each must have.

## Project layout

```text
src/
├── domain/      Pure business logic: no database, web or LLM
│   ├── snapshot/     the frozen DataSnapshot and its 8 tables
│   ├── process/      process definitions (YAML) for order-to-cash and procure-to-pay
│   ├── analytics/    operating model, metrics, bottleneck diagnosis, AI data catalog and query
│   └── simulation/   SimPy engine, scenario events, simulation levers
├── db/          SQLite: schema and migrations, dataset import, snapshot store, run history
├── agent/       LangGraph loop, tools, skills (prompt playbooks), guardrails, memory
├── api/         FastAPI routes and page payloads
└── cli/         `app serve | seed | migrate`
frontend/        Plain HTML, CSS and JS, no build step
datasets/        Demo datasets and their generators
```

## Checks

```bash
uv run ruff check src tests datasets/generators
uv run mypy src
uv run pytest -q
node --test tests/frontend/*.test.cjs
```

More detail is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): the request flow, the API list,
and how the agent works.
