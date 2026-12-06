"""Stateless singleton AgentRuntime with conversation-level locks and stream cancellation."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from queue import Queue
from threading import BoundedSemaphore, Event, Lock, Thread
from time import perf_counter
from typing import Any
from uuid import uuid4

from agent.core.graph import (
    GraphDependencies,
    bind_turn_io,
    build_agent_graph,
    extract_run_payload,
)
from agent.core.llm import LLMClient, LLMHealthStatus
from agent.guardrails import RuntimeLimits
from agent.guardrails.topic_guard import TopicGuard
from agent.memory import ConversationMemoryStore
from agent.skills import build_system_prompt
from agent.state import AgentTurnState
from agent.tools.contracts import Channel
from agent.tools.executor import ToolExecutor

SYSTEM_RULES = build_system_prompt()


class AgentRuntime:
    """Stateless process-wide facade orchestrating bounded LangGraph Agent turns."""

    def __init__(
        self,
        executor: ToolExecutor,
        store: ConversationMemoryStore,
        llm_client: LLMClient | None,
        *,
        max_rounds: int = 10,
        max_tool_calls: int = 24,
        max_concurrent_turns: int = 4,
        topic_guard: TopicGuard | None = None,
    ) -> None:
        self.executor = executor
        self.store = store
        self._llm_client: LLMClient | None = llm_client
        self._llm_health: dict[str, Any] | None = None
        self.max_rounds = max_rounds
        self.max_tool_calls = max_tool_calls

        # Conversations with a turn in progress (one at a time each) + global turn capacity.
        # A set, not a lock per conversation: it holds only running turns, so it stays small.
        self._registry_lock = Lock()
        self._active_conversations: set[str] = set()
        self._semaphore = BoundedSemaphore(max(1, max_concurrent_turns))

        self.graph = build_agent_graph(
            GraphDependencies(
                executor=executor,
                memory=store,
                get_llm_client=lambda: self.llm_client,
                get_limits=lambda: RuntimeLimits(
                    max_rounds=self.max_rounds,
                    max_tool_calls=self.max_tool_calls,
                ),
                system_prompt=SYSTEM_RULES,
                topic_guard=topic_guard,
            )
        )

    @property
    def llm_client(self) -> LLMClient | None:
        return self._llm_client

    @llm_client.setter
    def llm_client(self, value: LLMClient | None) -> None:
        # Invalidate cached connectivity status whenever the LLM client instance changes.
        self._llm_client = value
        self._llm_health = None

    def close(self) -> None:
        """Release underlying HTTP pools held by LLM clients on shutdown."""

        closer = getattr(self._llm_client, "close", None)
        if callable(closer):
            closer()

    def check_llm_health(self, *, force: bool = False) -> dict[str, Any]:
        """Validate LLM connectivity on startup or manual probe and cache the latest status."""

        client = self._llm_client
        if client is None:
            return LLMHealthStatus(
                status="disabled",
                provider="openai",
                model=None,
                checked_at=datetime.now(UTC).isoformat(),
                error="OPENAI_API_KEY is not configured",
            ).to_dict()

        if not force and self._llm_health is not None:
            return dict(self._llm_health)

        probe = getattr(client, "health_check", None)
        if callable(probe):
            result = probe()
            status_dict = result.to_dict() if isinstance(result, LLMHealthStatus) else dict(result)
        else:
            status_dict = LLMHealthStatus(
                status="unverified",
                provider="openai",
                model=getattr(client, "model", None),
                fallback_model=getattr(client, "fallback_model", None),
                checked_at=datetime.now(UTC).isoformat(),
            ).to_dict()
        self._llm_health = status_dict
        return dict(status_dict)

    def export_mermaid(self) -> str:
        """Render the compiled LangGraph topology as a Mermaid flowchart."""

        return str(self.graph.get_graph().draw_mermaid())

    def _acquire_turn_slot(self, conversation_id: str) -> str:
        """Take one global turn slot and the conversation, without blocking."""

        if not self._semaphore.acquire(blocking=False):
            raise ValueError("Runtime concurrency capacity reached; retry shortly")
        with self._registry_lock:
            busy = conversation_id in self._active_conversations
            if not busy:
                self._active_conversations.add(conversation_id)
        if busy:
            self._semaphore.release()
            raise ValueError("Conversation turn already in progress; retry after it finishes")
        return conversation_id

    def _release_turn_slot(self, conversation_id: str) -> None:
        with self._registry_lock:
            self._active_conversations.discard(conversation_id)
        self._semaphore.release()

    def _initial_state(
        self,
        message: str,
        *,
        snapshot_id: str,
        snapshot_as_of_time: str | None = None,
        snapshot_created_at: str | None = None,
        conversation_id: str | None = None,
        session_id: str | None = None,
        simulation_run_id: str | None = None,
        channel: Channel = "api",
    ) -> tuple[AgentTurnState, int]:
        """Build per-turn AgentTurnState injecting live snapshot metadata cleanly."""

        resolved_conv = conversation_id or str(uuid4())
        initial_state: AgentTurnState = {
            "agent_run_id": str(uuid4()),
            "conversation_id": resolved_conv,
            "channel": channel,
            "snapshot_id": snapshot_id,
            "snapshot_as_of_time": snapshot_as_of_time,
            "snapshot_created_at": snapshot_created_at,
            "user_message": message,
            "session_id": session_id,
            "run_id": simulation_run_id,
            "status": "running",
            "reply": "",
            "active_skills": [],
            "started_monotonic": perf_counter(),
            "events": [],
            "evidence": [],
            "evidence_digests": [],
            "model_usage": [],
            "security_events": [],
        }
        recursion_limit = max(32, self.max_rounds * 4 + 12)
        return initial_state, recursion_limit

    def run(
        self,
        message: str,
        *,
        snapshot_id: str,
        snapshot_as_of_time: str | None = None,
        snapshot_created_at: str | None = None,
        conversation_id: str | None = None,
        session_id: str | None = None,
        simulation_run_id: str | None = None,
        channel: Channel = "api",
    ) -> dict[str, Any]:
        """Execute one synchronous bounded turn using live request-time snapshot context."""

        initial_state, recursion_limit = self._initial_state(
            message,
            snapshot_id=snapshot_id,
            snapshot_as_of_time=snapshot_as_of_time,
            snapshot_created_at=snapshot_created_at,
            conversation_id=conversation_id,
            session_id=session_id,
            simulation_run_id=simulation_run_id,
            channel=channel,
        )
        slot = self._acquire_turn_slot(initial_state["conversation_id"])
        try:
            final_state = self.graph.invoke(
                initial_state,
                config={"recursion_limit": recursion_limit},
            )
            return extract_run_payload(final_state)
        finally:
            self._release_turn_slot(slot)

    def stream(
        self,
        message: str,
        *,
        snapshot_id: str,
        snapshot_as_of_time: str | None = None,
        snapshot_created_at: str | None = None,
        conversation_id: str | None = None,
        session_id: str | None = None,
        simulation_run_id: str | None = None,
        channel: Channel = "api",
    ) -> Iterator[dict[str, Any]]:
        """Stream live events for one turn and abort cleanly if the client disconnects."""

        # Step 1: Build live turn state and acquire per-conversation & global locks upfront.
        initial_state, recursion_limit = self._initial_state(
            message,
            snapshot_id=snapshot_id,
            snapshot_as_of_time=snapshot_as_of_time,
            snapshot_created_at=snapshot_created_at,
            conversation_id=conversation_id,
            session_id=session_id,
            simulation_run_id=simulation_run_id,
            channel=channel,
        )
        slot = self._acquire_turn_slot(initial_state["conversation_id"])
        event_queue: Queue[dict[str, Any] | None] = Queue()
        cancel_event = Event()

        # Step 2: Run LangGraph in a daemon worker thread with sink + cancel_event bound.
        def _worker() -> None:
            try:
                with bind_turn_io(event_queue.put, cancel_event):
                    final_state = self.graph.invoke(
                        initial_state,
                        config={"recursion_limit": recursion_limit},
                    )
                if not cancel_event.is_set():
                    event_queue.put({"type": "done", "payload": extract_run_payload(final_state)})
            except Exception as exc:  # pragma: no cover - defensive fallback
                if not cancel_event.is_set():
                    event_queue.put({"type": "error", "detail": str(exc)})
            finally:
                event_queue.put(None)
                self._release_turn_slot(slot)

        try:
            Thread(target=_worker, name="agent-runtime-stream", daemon=True).start()
        except BaseException:
            self._release_turn_slot(slot)  # the worker never ran, so it cannot release
            raise

        # Step 3: Yield queued events; set cancel_event immediately if caller drops connection.
        def _iterate() -> Iterator[dict[str, Any]]:
            try:
                while True:
                    item = event_queue.get()
                    if item is None:
                        break
                    yield item
            finally:
                cancel_event.set()

        return _iterate()
