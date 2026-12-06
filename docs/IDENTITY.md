# Identity and authorization (design)

**Status: design only. Nothing on this page is implemented.**

## Today

Alex has no sign-in. It is meant to run on one machine for one user.

- Write endpoints (dataset import, approval decisions) accept requests from localhost only, or
  with an `X-Upload-Token` header when `BC_UPLOAD_TOKEN` is set. The token is a shared secret
  and does not identify a person.
- `decided_by` on an approval is a name the caller types. It is stored as
  `decided_by_claimed` because nothing verifies it.
- Read endpoints are open to whoever can reach the server. Anyone who knows or guesses a run
  ID can read it with `GET /api/assistant/runs/{id}`, including the question, the reply and the
  evidence. The same is true of conversations, approvals and drafts.
- The agent acts with the server's full authority, limited only by its tool list, the scope
  check and human approval.

The audit log already has space for identity. Every row records a `channel`,
`conversation_id`, `agent_run_id` and `approval_id`, and the hash chain makes later edits
detectable. A principal would be one more column in the same chain.

## Goals

1. Every request carries a verified **principal** (user ID and tenant), recorded on each audit
   row and approval.
2. A user can read and continue only their own conversations and runs.
3. An approval is decided by someone other than the requester, who holds an approver role.
4. The agent has its own service identity, and each tool runs with a defined scope on the
   user's behalf (delegated, not ambient, authority).

## 1. Caller identity: OIDC JWT

- An external OpenID Connect provider (for example Amazon Cognito or Keycloak) signs users
  in. The web app uses the authorization-code flow with PKCE, and API clients send
  `Authorization: Bearer <access token>`.
- A FastAPI dependency checks the token on every request: signature against the issuer's
  JWKS (cached, with key rotation), `iss`, `aud`, `exp`/`nbf` with small clock skew, and
  `token_use = access`. A missing or bad token gets `401`.
- The dependency produces a `Principal(user_id=sub, tenant_id, roles, auth_time)`.
  `user_id` is the token's `sub`. **Tenant and roles are not read from the token.**

### Tenant and roles come from the database

Following the CS5224 project's approach, membership in the database decides tenant and role,
and group claims in the token are not trusted:

```text
memberships(user_id, tenant_id, role, granted_by, granted_at, revoked_at)
role ∈ {viewer, analyst, approver, admin}
```

A token proves who the caller is. The database says what that caller may do. Revoking a
membership takes effect on the next request, and an identity provider that is misconfigured
or compromised cannot grant roles by adding a group claim. A user with no active membership
gets `403`.

## 2. Principal in the execution context and the audit

- `ToolExecutionContext` gains `principal_id` and `tenant_id`. These are set by the runtime
  from the request, never by the model or from tool arguments.
- `tool_call_audit`, `agent_runs`, `approval_requests` and `purchase_order_drafts` gain
  `principal_id` and `tenant_id`. The audit columns are part of `row_hash`. The schema
  version goes up, so older rows still verify with the old field list.
- `decided_by_claimed` stays for history. A new `decided_by_principal` holds the verified ID.

## 3. Ownership checks

- `agent_runs`, conversations and simulation sessions record their owner (`principal_id`,
  `tenant_id`) when created.
- `GET /api/assistant/runs/{id}`, conversation history, `POST /api/assistant[/stream]` with
  an existing `conversation_id`, and session endpoints load the row and check
  `owner == principal` (or an admin role in the same tenant). A mismatch returns `404`, not
  `403`, so IDs from other users cannot be probed.
- The executor's scope check also requires that sessions and runs named in tool arguments
  belong to the caller's tenant (today it checks only the snapshot).
- Approvals list only the caller's tenant. Business data and snapshots become per-tenant
  (`tenant_id` on the import and snapshot tables); the import endpoint requires `admin`.

## 4. Approval roles and separation of duties

- Filing a request requires `analyst`. Deciding requires `approver` in the same tenant.
- `requester ≠ approver`: the decision endpoint rejects a decision when the principal is the
  one whose turn created the request (`403`, recorded as a refused decision in the audit).
- Per-tool limits can depend on the role (for example a higher `BC_PO_MAX_AMOUNT` for a
  second-level approver, or two approvals above a threshold). These are configuration of the
  existing preview check.
- MCP keeps the current rule: MCP clients file requests and never decide them.

## 5. The agent's own identity and delegated scope

- The agent runs as a **service principal** (an OIDC client-credentials client, for example
  `svc-alex-agent`) with its own entry in `memberships`.
- A turn runs **on behalf of** a user. The effective permission of a tool call is the
  intersection of the user's role, the agent service's role and the tool's declared scope:

  | Tool access | Needs (user) | Needs (agent service) |
  | :--- | :--- | :--- |
  | `read`, `simulate` | `viewer` | `agent:read` |
  | `act` (files a request) | `analyst` | `agent:propose` |
  | executing an approved `act` | approver's decision | `agent:execute` |

- The audit row records both: `principal_id` (the user) and `actor_id` (the agent service, or
  `human` for a decision). It is then clear who asked, who acted and who approved.
- The MCP server authenticates its clients the same way. In stdio mode the local user is the
  principal. Over HTTP, bearer tokens follow the MCP authorization spec (an OAuth 2.1
  protected resource), checked by the same dependency.

## Rollout

1. Add the `Principal` dependency in "optional" mode: record it when a token is present, and
   change nothing else.
2. Add the owner columns and backfill existing rows to a single default tenant and owner.
3. Enforce ownership checks and `401`/`403`. Keep the `BC_UPLOAD_TOKEN` localhost path only
   for a single-user mode that must be turned on explicitly.
4. Enforce approval roles and `requester ≠ approver`.
5. Add the agent service principal and the delegated-scope check in the executor's
   `_authorize` step.

## Not in scope

Fine-grained row-level permissions inside a tenant, SCIM provisioning, and storing secrets in
the database. The identity provider manages sessions and MFA.
