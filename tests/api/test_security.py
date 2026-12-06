"""Write endpoints stay closed to non-loopback callers unless BC_UPLOAD_TOKEN is set."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from api.mcp_server import serve_http
from api.settings import Settings

DEMO_DATA_DIR = Path(__file__).parents[2] / "datasets/adventureworks_demo"


def _settings(tmp_path: Path, host: str = "127.0.0.1") -> Settings:
    return Settings(
        db_path=tmp_path / "demo.db", host=host, host_port=8000, demo_data_dir=DEMO_DATA_DIR
    )


@pytest.mark.parametrize(
    ("configured_host", "peer", "expected"),
    [
        # settings say loopback, but the request came over the network (uvicorn --host 0.0.0.0)
        ("127.0.0.1", ("192.168.1.20", 50000), 503),
        ("0.0.0.0", ("127.0.0.1", 50000), 503),
        ("127.0.0.1", ("127.0.0.1", 50000), 200),
    ],
)
def test_import_requires_a_local_peer_and_a_local_bind(
    tmp_path: Path, configured_host: str, peer: tuple[str, int], expected: int
) -> None:
    app = create_app(_settings(tmp_path, configured_host))
    with TestClient(app, client=peer) as client:
        response = client.post("/api/v1/data/import/demo", json={"dataset": "northwind_mini"})
    assert response.status_code == expected


def test_mcp_http_refuses_a_non_local_bind() -> None:
    with pytest.raises(ValueError, match="loopback"):
        serve_http(None, host="0.0.0.0", port=0)  # type: ignore[arg-type]
