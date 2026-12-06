"""Write-endpoint guard shared by dataset imports and approval decisions."""

from __future__ import annotations

import secrets

from fastapi import HTTPException, Request

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def authorize_local_or_token(request: Request, supplied: str | None) -> None:
    """Require ``X-Upload-Token`` when ``BC_UPLOAD_TOKEN`` is set; otherwise allow only a
    server bound to loopback (local development)."""

    configured = request.app.state.settings.upload_token
    if configured is not None:
        if supplied is None or not secrets.compare_digest(supplied, configured):
            raise HTTPException(status_code=403, detail="Invalid upload authorization")
        return
    if request.app.state.settings.host in LOCAL_HOSTS:
        return
    raise HTTPException(
        status_code=503, detail="Disabled when non-local without BC_UPLOAD_TOKEN"
    )
