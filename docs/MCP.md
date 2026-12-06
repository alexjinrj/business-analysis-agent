# MCP server

`uv run app mcp` serves Alex's business tools to any MCP client: MCP Inspector, Claude
Desktop, or another agent. External agents get the same governed access the built-in
assistant has: the same tool definitions, the same checks and the same audit log.

## Run it

```bash
uv run app mcp                         # stdio (for Claude Desktop, Inspector "STDIO")
uv run app mcp --http                  # streamable HTTP at http://127.0.0.1:8765/mcp
uv run app mcp --http --port 9000      # another port
# --host accepts loopback addresses only: the HTTP transport has no authentication
```

The server reads `.env` like `app serve` and uses the same database (`BC_DB_PATH`, default
`.local/state.db`). Seed the data first (`uv run app seed`) if the database is empty.

The HTTP transport has **no authentication**. It binds to `127.0.0.1` by default, and
DNS-rebinding protection only accepts `localhost`/`127.0.0.1` hosts and origins. Do not bind
it to a public interface.

## What every call goes through

Tool definitions (name, description, input JSON schema) are generated from the same
`ToolRegistry` as the agent's: there is no second, hand-written set. Each `tools/call` runs
through the same `ToolExecutor`:

1. **Snapshot binding**: the call is bound to the *current* base snapshot at call time.
2. **Validation**: arguments are checked against the tool's schema (`INVALID_ARGUMENTS`).
3. **Scope check**: IDs from another snapshot, or unknown IDs, are refused with
   `SCOPE_REJECTED`, and nothing about them is returned.
4. **Audit**: one row in `tool_call_audit` with `channel = "mcp"`. It goes into the same
   tamper-evident hash chain (`uv run app audit verify`). Every call made in one MCP session
   shares a `conversation_id` and an `agent_run_id`.
5. **Untrusted-data marking and size limit**: the result passes through
   `guard_tool_payload`, the same step the agent uses. Results carry
   `"_data_trust": "untrusted_fact_only"`. Instruction-like text in data fields is flagged
   (`_security_notice`, `_flagged_paths`), and results over 24,000 characters become a
   `RESULT_TOO_LARGE` error.

The result comes back as JSON text and as `structuredContent`, with `isError` set when the
status is `error`.

## Which tools are exposed

**Default: every `core` tool except `activate_skill` and `web_search`.** With the reference
tools that is `inspect_snapshot`, `describe_tables`, `query_snapshot_records`,
`diagnose_bottleneck`, `get_simulation_session` and `propose_purchase_order`.

Skill gating: the agent unlocks specialist tools during a turn by calling `activate_skill`.
An MCP tool list is fixed for a session, so the MCP server does **not** expose
`activate_skill`. Specialist tools are exposed only when an operator names them:

```bash
BC_MCP_TOOLS=inspect_snapshot,query_snapshot_records,list_simulation_levers,run_what_if_simulation
```

`BC_MCP_TOOLS` replaces the default list. An unknown name stops the server at startup. A call
to a tool that is not exposed returns `UNKNOWN_TOOL` and is audited. `web_search` (public web
content) is never exposed unless it is listed and `TAVILY_API_KEY` is set.

## Actions need a human

`act` tools (today: `propose_purchase_order`) **only file an approval request** over MCP.
The response has `"status": "pending_approval"` and an `approval_id`; nothing is ordered and
no draft is written. The MCP server offers **no approve or reject tool**. A person decides in
the web app (**Approvals** page) or through `POST /api/v1/approvals/{id}/decision`; see the
README section "Human approval". An MCP request has no chat run behind it, so its
`agent_run_url` link in the approvals API does not resolve.

## MCP Inspector

```bash
npx @modelcontextprotocol/inspector uv run app mcp
```

Or start `uv run app mcp --http`, open the Inspector, choose **Streamable HTTP**, and connect
to `http://127.0.0.1:8765/mcp`. **Tools → List Tools**, then call `inspect_snapshot` with
`{}`.

## Claude Desktop

Add the server to `claude_desktop_config.json` (macOS:
`~/Library/Application Support/Claude/claude_desktop_config.json`), using the absolute path
of your checkout:

```json
{
  "mcpServers": {
    "alex": {
      "command": "uv",
      "args": ["run", "--directory", "/absolute/path/to/Show-me-your-agent", "app", "mcp"],
      "env": { "BC_MCP_TOOLS": "" }
    }
  }
}
```

Restart Claude Desktop. The tools appear under the `alex` server. Purchase-order proposals
show up in the web app's Approvals page.
