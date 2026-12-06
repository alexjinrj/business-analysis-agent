"""Composition root registering reference tools + progressive skills onto AgentRuntime."""

from __future__ import annotations

from agent.core.llm import LLMClient, load_llm_client_from_env
from agent.guardrails.topic_guard import TopicGuard, load_topic_guard_from_env
from agent.runtime import AgentRuntime
from agent.skills import make_activate_skill_tool
from agent.tools import ToolExecutor, ToolRegistry
from agent.tools.approvals import approval_ttl_from_env
from agent.tools.reference import (
    PurchaseOrderLimits,
    load_web_search_tools_from_env,
    make_purchase_order_tools,
    make_simulation_tools,
    make_snapshot_tools,
)
from api.context import DemoContext
from db.agent_store import AgentStore
from db.approval_store import ApprovalStore


def build_registry(context: DemoContext, approvals: ApprovalStore) -> ToolRegistry:
    """Every tool the agent can use: activate_skill, snapshot, simulation and approval tools,
    and ``web_search`` when ``TAVILY_API_KEY`` is set. MCP and evals use the same registry."""

    return ToolRegistry(
        [
            make_activate_skill_tool(),
            *make_snapshot_tools(context.load_snapshot, context.process_catalog),
            *make_simulation_tools(
                context.load_snapshot, context.simulations, context.process_catalog
            ),
            *make_purchase_order_tools(
                context.load_snapshot,
                approvals.save_purchase_order_draft,
                PurchaseOrderLimits.from_env(),
            ),
            *load_web_search_tools_from_env(),
        ]
    )


def build_executor(context: DemoContext, registry: ToolRegistry | None = None) -> ToolExecutor:
    """The single ToolExecutor: scope check, audit and approval sink all bound to the DB."""

    store = AgentStore(context.engine)
    approvals = ApprovalStore(context.engine)
    return ToolExecutor(
        registry or build_registry(context, approvals),
        store.check_scope,
        store.audit,
        approvals=approvals,
        approval_ttl=approval_ttl_from_env(),
    )


def build_runtime(
    context: DemoContext,
    *,
    use_llm: bool = True,
    llm_client: LLMClient | None = None,
    topic_guard: TopicGuard | None = None,
) -> AgentRuntime:
    """Assemble the AgentRuntime around the shared executor."""

    client = llm_client if llm_client is not None else (
        load_llm_client_from_env() if use_llm else None
    )
    return AgentRuntime(
        build_executor(context),
        AgentStore(context.engine),
        client,
        topic_guard=topic_guard if topic_guard is not None else load_topic_guard_from_env(),
    )
