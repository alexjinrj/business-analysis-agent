"""FastAPI application factory assembling lifespan context, routes, and static SPA assets."""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
from fastapi import FastAPI, Request

from api.context import DemoContext
from api.encoding import DecimalJSONResponse
from api.settings import Settings, load_settings


def get_context(request: Request) -> DemoContext:
    """Return the initialized DemoContext attached to FastAPI application state."""

    context = getattr(request.app.state, "context", None)
    if not isinstance(context, DemoContext):  # pragma: no cover - defensive
        raise RuntimeError("demo context is not initialized")
    return context


def _resume_interrupted_approvals(app: FastAPI) -> None:
    """Finish approved actions a previous process stopped before executing."""

    from api.approval_service import ApprovalService

    context = app.state.context
    service = ApprovalService(
        app.state.approvals, app.state.runtime.executor, lambda: context.base_snapshot_id
    )
    resumed = service.resume_interrupted()
    if resumed:
        logging.getLogger("business_coordinator.startup").warning(
            "Resumed %d approved action(s) interrupted before execution: %s",
            len(resumed),
            ", ".join(resumed),
        )


async def _probe_llm(app: FastAPI) -> None:
    """Optional cold-start LLM connectivity probe (non-blocking; logs connected/fallback/error)."""

    if (
        app.state.runtime.llm_client is None
        or os.getenv("BC_VALIDATE_LLM_ON_STARTUP", "1") == "0"
    ):
        return
    logger = logging.getLogger("business_coordinator.startup")
    try:  # a network probe: keep it off the event loop
        health = await anyio.to_thread.run_sync(
            lambda: app.state.runtime.check_llm_health(force=True)
        )
        if health.get("status") in {"connected", "degraded_fallback"}:
            logger.info("LLM connectivity validated: %s", health)
        else:
            logger.warning("LLM connectivity check warning: %s", health)
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("LLM cold-start health probe failed unexpectedly: %s", exc)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Application factory for the Business Coordinator API and browser UI."""

    resolved = settings if settings is not None else load_settings()

    # Step 1: Bootstrap SQLite, base DataSnapshot, and LangGraph AgentRuntime on startup.
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        from api.runtime import build_runtime
        from db.approval_store import ApprovalStore

        app.state.context = DemoContext.bootstrap(resolved)
        app.state.runtime = None
        try:
            app.state.runtime = build_runtime(app.state.context)
            app.state.approvals = ApprovalStore(app.state.context.engine)
            _resume_interrupted_approvals(app)
            await _probe_llm(app)
            yield
        finally:  # also when startup fails part way
            if app.state.runtime is not None:
                app.state.runtime.close()
            app.state.context.engine.dispose()

    # Step 2: Instantiate FastAPI with deterministic Decimal JSON serialization.
    app = FastAPI(
        title="Business Coordinator Demo",
        version="0.1.0",
        default_response_class=DecimalJSONResponse,
        lifespan=lifespan,
    )
    app.state.settings = resolved

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    # Step 3: Mount all domain routers (imported locally to avoid circular import of get_context).
    from api.routes import ALL_ROUTERS

    for router in ALL_ROUTERS:
        app.include_router(router)

    # Step 4: Serve the static browser SPA at root after API routes take precedence.
    _mount_static(app, resolved.web_dir)

    return app


def _mount_static(app: FastAPI, web_dir: Path) -> None:
    from fastapi.staticfiles import StaticFiles

    if web_dir.is_dir():
        app.mount("/", StaticFiles(directory=web_dir, html=True), name="frontend")
