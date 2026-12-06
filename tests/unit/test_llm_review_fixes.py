"""LLM client: malformed tool calls reach the executor, streams report usage, and a request
waits no longer than the turn's deadline."""

from __future__ import annotations

import json
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from time import monotonic, perf_counter, sleep
from typing import Any

import pytest

from agent.core.llm import LLMError, OpenAIClient, request_deadline


def _chunk(delta: dict[str, Any] | None = None, **extra: Any) -> dict[str, Any]:
    choices = [] if delta is None else [{"index": 0, "delta": delta}]
    return {"id": "c1", "object": "chat.completion.chunk", "choices": choices, **extra}


class _Server:
    def __init__(self, frames: list[dict[str, Any]], delay: float = 0.0) -> None:
        self.bodies: list[dict[str, Any]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                outer.bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                sleep(delay)
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for frame in frames:
                        self.wfile.write(f"data: {json.dumps(frame)}\n\n".encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                except OSError:
                    pass  # the client gave up first

            def log_message(self, format: str, *args: Any) -> None:
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"


@pytest.fixture
def serve() -> Iterator[Any]:
    servers: list[_Server] = []

    def start(frames: list[dict[str, Any]], delay: float = 0.0) -> _Server:
        servers.append(_Server(frames, delay))
        return servers[-1]

    yield start
    for server in servers:
        server.httpd.shutdown()


def _client(url: str) -> OpenAIClient:
    return OpenAIClient(api_key="test-key", model="test-model", base_url=url, timeout_seconds=30)


def test_tool_call_with_malformed_arguments_is_kept_for_the_executor(serve: Any) -> None:
    broken = '{"sku": "TI-M823", "quantity": '
    server = serve(
        [
            _chunk(
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_bad",
                            "type": "function",
                            "function": {"name": "propose_purchase_order", "arguments": broken},
                        }
                    ],
                }
            ),
            _chunk({}, usage=None),
        ]
    )
    reply = _client(server.url).stream_complete([{"role": "user", "content": "order"}], [])
    [call] = reply["tool_calls"]
    assert call["id"] == "call_bad"
    assert call["function"] == {"name": "propose_purchase_order", "arguments": broken}


def test_streamed_reply_asks_for_and_reports_token_usage(serve: Any) -> None:
    usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    server = serve([_chunk({"role": "assistant", "content": "Hi"}), _chunk(None, usage=usage)])
    reply = _client(server.url).stream_complete([{"role": "user", "content": "hi"}], [])
    assert server.bodies[0]["stream_options"] == {"include_usage": True}
    assert reply["_usage"]["total_tokens"] == 15


def test_request_does_not_outlive_the_turn_deadline(serve: Any) -> None:
    server = serve([_chunk({"role": "assistant", "content": "late"})], delay=5.0)
    client = _client(server.url)
    client.min_request_seconds = 0.3
    started = perf_counter()
    with request_deadline(monotonic() + 0.3), pytest.raises(LLMError):
        client.stream_complete([{"role": "user", "content": "hi"}], [])
    assert perf_counter() - started < 4.0  # 3 attempts x 0.3s plus backoff, not 3 x 30s


def test_executor_rejects_the_raw_arguments() -> None:
    from agent.tools.executor import ToolRejected, _parse_arguments

    with pytest.raises(ToolRejected) as caught:
        _parse_arguments('{"sku": "TI-M823", "quantity": ')
    assert caught.value.code == "INVALID_ARGUMENTS"
