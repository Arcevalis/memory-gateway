from __future__ import annotations

import asyncio
import json
import socket
from collections import deque
from typing import Any

import httpx
import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from memory_gateway.app import create_app
from memory_gateway.config import Config
from memory_gateway.extractor import EXTRACTION_MARKER


class MockState:
    def __init__(self) -> None:
        self.n_ctx = 32768
        self.tokenize_fail = False
        self.props_fail = False
        self.health_ok = True
        self.chat_specs: deque[dict[str, Any]] = deque()
        self.default_chat: dict[str, Any] = {
            "kind": "json",
            "content": "Default answer.",
            "finish_reason": "stop",
        }
        self.chat_requests: list[dict[str, Any]] = []
        self.extraction_requests: list[dict[str, Any]] = []
        self.extraction_specs: deque[dict[str, Any]] = deque()
        self.proxy_requests: list[dict[str, Any]] = []
        self.sse_bodies: list[bytes] = []

    def queue_chat(self, **spec: Any) -> None:
        self.chat_specs.append(spec)

    def queue_extraction(self, content: Any, delay: float = 0.0) -> None:
        spec = {"content": content if isinstance(content, str) else json.dumps(content)}
        if delay:
            spec["delay"] = delay
        self.extraction_specs.append(spec)


def _is_extraction_payload(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return False
    for message in messages:
        if (
            isinstance(message, dict)
            and message.get("role") == "system"
            and EXTRACTION_MARKER in str(message.get("content", ""))
        ):
            return True
    return False


def _as_fragments(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    return [str(item) for item in value]


def _sse_body(state: MockState, spec: dict[str, Any]) -> bytes:
    if spec.get("kind") == "sse_raw":
        body = spec.get("body", b"")
        if isinstance(body, str):
            body = body.encode("utf-8")
        state.sse_bodies.append(body)
        return body
    events: list[dict[str, Any]] = []
    base = {
        "id": "chatcmpl-mock",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "mock-model",
    }
    if spec.get("role_chunk", True):
        events.append(
            {
                **base,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": None,
                        "delta": {"role": "assistant", "content": None},
                    }
                ],
            }
        )
    for fragment in _as_fragments(spec.get("reasoning")):
        events.append(
            {
                **base,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": None,
                        "delta": {"reasoning_content": fragment},
                    }
                ],
            }
        )
    if spec.get("tool_calls"):
        events.append(
            {
                **base,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": None,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "lookup", "arguments": "{}"},
                                }
                            ]
                        },
                    }
                ],
            }
        )
    for fragment in _as_fragments(spec.get("content")):
        events.append(
            {
                **base,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": None,
                        "delta": {"content": fragment},
                    }
                ],
            }
        )
    events.append(
        {
            **base,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": spec.get("finish_reason", "stop"),
                    "delta": {},
                }
            ],
        }
    )
    if spec.get("usage") is not None:
        events.append({**base, "choices": [], "usage": spec["usage"]})
    body = b"".join(
        b"data: " + json.dumps(event, ensure_ascii=False).encode("utf-8") + b"\n\n"
        for event in events
    )
    if spec.get("done", True):
        body += b"data: [DONE]\n\n"
    state.sse_bodies.append(body)
    return body


def create_mock_app(state: MockState) -> Starlette:
    async def health(request: Request) -> Response:
        if state.health_ok:
            return JSONResponse({"status": "ok"})
        return JSONResponse({"status": "error"}, status_code=503)

    async def props(request: Request) -> Response:
        if state.props_fail:
            return JSONResponse({"error": "props unavailable"}, status_code=500)
        return JSONResponse(
            {
                "default_generation_settings": {"n_ctx": state.n_ctx},
                "chat_template_caps": {
                    "supports_reasoning_effort": True,
                    "reasoning_effort_levels": ["low", "high", "xhigh"],
                },
            }
        )

    async def tokenize(request: Request) -> Response:
        if state.tokenize_fail:
            return JSONResponse({"error": "not found"}, status_code=404)
        try:
            data = await request.json()
        except ValueError:
            return JSONResponse({"error": "bad json"}, status_code=400)
        content = data.get("content", "") if isinstance(data, dict) else ""
        if not isinstance(content, str):
            content = ""
        count = max(1, len(content) // 4) if content else 0
        return JSONResponse({"tokens": list(range(count))})

    async def chat(request: Request) -> Response:
        raw = await request.body()
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            parsed = None
        if parsed is not None and _is_extraction_payload(parsed):
            state.extraction_requests.append(
                {"headers": dict(request.headers), "json": parsed}
            )
            spec = (
                state.extraction_specs.popleft()
                if state.extraction_specs
                else {"content": '{"remember": [], "forget": []}'}
            )
            delay = float(spec.get("delay", 0.0))
            if delay > 0:
                await asyncio.sleep(delay)
            status = int(spec.get("status", 200))
            if status != 200:
                return JSONResponse(
                    {"error": {"message": "mock extraction error"}},
                    status_code=status,
                )
            content = spec.get("content", '{"remember": [], "forget": []}')
            if not isinstance(content, str):
                content = json.dumps(content)
            return JSONResponse(
                {
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": content},
                        }
                    ]
                }
            )
        state.chat_requests.append(
            {
                "headers": dict(request.headers),
                "json": parsed,
                "raw": raw,
            }
        )
        if parsed is None:
            return JSONResponse({"error": "bad request"}, status_code=400)
        spec = state.chat_specs.popleft() if state.chat_specs else dict(state.default_chat)
        kind = spec.get("kind", "json")
        status = int(spec.get("status", 200))
        if kind == "error":
            return JSONResponse(
                spec.get("json", {"error": {"message": "mock upstream error"}}),
                status_code=status,
            )
        if kind in ("sse", "sse_raw"):
            body = _sse_body(state, spec)
            chunk_size = int(spec.get("chunk_size", 23))

            async def stream() -> Any:
                for index in range(0, len(body), chunk_size):
                    yield body[index : index + chunk_size]

            return StreamingResponse(
                stream(),
                status_code=status,
                media_type="text/event-stream",
            )
        if kind == "json_raw":
            body = spec.get("body", b"")
            if isinstance(body, str):
                body = body.encode("utf-8")
            return Response(
                content=body,
                status_code=status,
                headers={"content-type": spec.get("content_type", "application/json")},
            )
        message: dict[str, Any] = {
            "role": "assistant",
            "content": spec.get("content", "Default answer."),
        }
        if spec.get("reasoning") is not None:
            message["reasoning_content"] = spec["reasoning"]
        if spec.get("tool_calls"):
            message["tool_calls"] = spec["tool_calls"]
        payload = {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "created": 1,
            "model": "mock-model",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": spec.get("finish_reason", "stop"),
                    "message": message,
                }
            ],
            "usage": spec.get(
                "usage",
                {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            ),
        }
        return JSONResponse(payload, status_code=status)

    async def catchall(request: Request) -> Response:
        raw = await request.body()
        try:
            parsed = json.loads(raw.decode("utf-8")) if raw else None
        except (UnicodeDecodeError, json.JSONDecodeError):
            parsed = None
        state.proxy_requests.append(
            {
                "method": request.method,
                "path": request.url.path,
                "query": request.url.query,
                "headers": dict(request.headers),
                "raw": raw,
                "json": parsed,
            }
        )
        path = request.url.path
        if path == "/v1/models":
            return JSONResponse(
                {"object": "list", "data": [{"id": "mock-model", "object": "model"}]}
            )
        if path == "/v1/completions":
            return JSONResponse({"ok": True, "echo": parsed})
        if path in ("/api/v0/models", "/v1/responses", "/v1/props"):
            return JSONResponse({"error": "not found"}, status_code=404)
        return JSONResponse({"error": "not found", "path": path}, status_code=404)

    routes = [
        Route("/health", health, methods=["GET"]),
        Route("/props", props, methods=["GET"]),
        Route("/tokenize", tokenize, methods=["POST"]),
        Route("/v1/chat/completions", chat, methods=["POST"]),
        Route(
            "/{path:path}",
            catchall,
            methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
        ),
    ]
    return Starlette(routes=routes)


def _free_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = int(sock.getsockname()[1])
    sock.close()
    return port


@pytest.fixture
async def mock_upstream():
    state = MockState()
    app = create_mock_app(state)
    port = _free_port()
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="error",
        access_log=False,
    )
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())
    for _ in range(300):
        if getattr(server, "started", False):
            break
        await asyncio.sleep(0.01)
    else:
        server.should_exit = True
        await task
        raise RuntimeError("mock upstream did not start")
    try:
        yield state, f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        await task


@pytest.fixture
async def gateway_factory(mock_upstream, tmp_path):
    state, upstream_url = mock_upstream
    opened: list[tuple[Starlette, httpx.AsyncClient]] = []

    async def factory(**overrides: Any):
        defaults: dict[str, Any] = {
            "auto_extract": False,
            "silent_memory": False,
            "inject_exchanges": True,
        }
        defaults.update(overrides)
        config = Config(
            upstream=upstream_url,
            db_path=tmp_path / f"memory-{len(opened)}.sqlite3",
            token="test-token",
            **defaults,
        )
        app = create_app(config)
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://gateway",
        )
        opened.append((app, client))
        return app, client

    try:
        yield factory, state
    finally:
        for app, client in opened:
            await client.aclose()
            await app.state.extractor.close()
            await app.state.upstream.close()
            await asyncio.to_thread(app.state.store.close)


@pytest.fixture
async def gateway(gateway_factory):
    factory, state = gateway_factory
    app, client = await factory()
    yield client, state, app
