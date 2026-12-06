"""Write-endpoint guard shared by dataset imports and approval decisions."""

from __future__ import annotations

import secrets

from fastapi import HTTPException, Request

LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def is_local_host(host: str | None) -> bool:
    return host in LOCAL_HOSTS


def authorize_local_or_token(request: Request, supplied: str | None) -> None:
    """Require ``X-Upload-Token`` when ``BC_UPLOAD_TOKEN`` is set; otherwise allow only a
    loopback request to a server configured for loopback (local development).

    Both are checked: ``settings.host`` can disagree with the address uvicorn actually binds
    (``uvicorn api.main:app --host 0.0.0.0``), and the peer address is what really arrived.
    """

    configured = request.app.state.settings.upload_token
    if configured is not None:
        if supplied is None or not secrets.compare_digest(supplied, configured):
            raise HTTPException(status_code=403, detail="Invalid upload authorization")
        return
    peer = request.client.host if request.client is not None else None
    if is_local_host(request.app.state.settings.host) and is_local_host(peer):
        return
    raise HTTPException(
        status_code=503, detail="Disabled for non-local requests without BC_UPLOAD_TOKEN"
    )
