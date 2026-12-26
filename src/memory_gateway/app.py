from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from .config import Config
from .extractor import MemoryExtractor, build_visible_conversation
from .retrieval import (
    RenderedBlock,
    SILENT_MEMORY_POLICY,
    build_fts_match,
    collect_candidates,
    estimate_request_tokens,
    estimate_tokens,
    render_block,
    tokenize_for_search,
    user_query_text,
    user_text_from_message,
)
from .sse import AssistantCapture, extract_nonstream
from .store import MemoryStore
from .upstream import UpstreamClient


logger = logging.getLogger("memory_gateway")

HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)
MAX_CONVERSATION_HINT = 256


class _BodyTooLarge(Exception):
    pass


def _json_error(status_code: int, message: str, error_type: str = "gateway_error") -> JSONResponse:
    return JSONResponse(
        {"error": {"message": message, "type": error_type}},
        status_code=status_code,
    )


def _authorize(request: Request) -> Response | None:
    config: Config = request.app.state.config
    if config.allow_no_auth:
        return None
    header = request.headers.get("authorization", "")
    scheme, separator, token = header.partition(" ")
    if (
        separator
        and scheme.lower() == "bearer"
        and bool(config.token)
        and hmac.compare_digest(token.strip(), config.token)
    ):
        return None
    return JSONResponse(
        {
            "error": {
                "message": "Invalid or missing gateway token",
                "type": "authentication_error",
            }
        },
        status_code=401,
        headers={"WWW-Authenticate": "Bearer"},
    )


def _filter_request_headers(request: Request, *, strip_content_length: bool) -> dict[str, str]:
    connection_tokens = {
        token.strip().lower()
        for token in request.headers.get("connection", "").split(",")
        if token.strip()
    }
    result: dict[str, str] = {}
    for key, value in request.headers.items():
        lower = key.lower()
        if lower in HOP_BY_HOP or lower in connection_tokens:
            continue
        if lower in ("host", "authorization", "accept-encoding"):
            continue
        if strip_content_length and lower == "content-length":
            continue
        result[key] = value
    result["Accept-Encoding"] = "identity"
    return result


def _filter_response_headers(headers: httpx.Headers) -> dict[str, str]:
    connection_tokens = {
        token.strip().lower()
        for token in headers.get("connection", "").split(",")
        if token.strip()
    }
    result: dict[str, str] = {}
    for key, value in headers.multi_items():
        lower = key.lower()
        if lower in HOP_BY_HOP or lower in connection_tokens:
            continue
        if lower in ("content-length", "content-encoding"):
            continue
        result[key] = value
    return result


def _upstream_url(request: Request) -> str:
    config: Config = request.app.state.config
    url = f"{config.upstream.rstrip('/')}{request.url.path}"
    if request.url.query:
        url += "?" + request.url.query
    return url


async def _read_limited_body(request: Request, limit: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > limit:
            raise _BodyTooLarge()
        chunks.append(chunk)
    return b"".join(chunks)


def _declared_length(request: Request) -> int | None:
    value = request.headers.get("content-length")
    if value is None:
        return None
    try:
        length = int(value, 10)
    except ValueError:
        return None
    return length if length >= 0 else None


def _find_last_user_index(messages: list[Any]) -> int | None:
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, dict) and message.get("role") == "user":
            return index
    return None


def _insert_silent_policy(messages: list[Any], enabled: bool) -> list[Any]:
    working = list(messages)
    if not enabled:
        return working
    insert_at = 0
    while insert_at < len(working):
        message = working[insert_at]
        if isinstance(message, dict) and message.get("role") in ("system", "developer"):
            insert_at += 1
        else:
            break
    working.insert(insert_at, {"role": "system", "content": SILENT_MEMORY_POLICY})
    return working


def _header(request: Request, name: str) -> str | None:
    value = request.headers.get(name)
    if value is None:
        return None
    value = value.strip()
    return value[:MAX_CONVERSATION_HINT] or None


def _int_query(request: Request, name: str, default: int, minimum: int, maximum: int) -> int:
    raw = request.query_params.get(name)
    if raw is None:
        return default
    try:
        value = int(raw, 10)
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


async def _read_json_object(request: Request) -> dict[str, Any] | None:
    try:
        raw = await request.body()
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


async def _archive_exchange(
    store: MemoryStore,
    extractor: MemoryExtractor,
    user_text: str,
    assistant_text: str,
    conversation_hint: str | None,
    source_messages: list[Any],
    source_model: str | None,
) -> None:
    try:
        await asyncio.to_thread(
            store.add_exchange,
            user_text,
            assistant_text,
            conversation_hint,
        )
    except Exception:
        logger.exception("failed to store completed exchange")
        return
    if not extractor.config.auto_extract:
        return
    try:
        conversation = build_visible_conversation(
            source_messages,
            assistant_text,
            max_messages=extractor.config.extract_context_messages,
            max_chars=extractor.config.extract_context_chars,
        )
        extractor.submit(conversation, source_model)
    except Exception:
        logger.exception("could not queue memory extraction")


async def _build_memory_for_request(
    upstream: UpstreamClient,
    body: dict[str, Any],
    candidates: list[Any],
    config: Config,
) -> RenderedBlock | None:
    n_ctx = await upstream.get_n_ctx()
    if n_ctx is None:
        n_ctx = config.n_ctx_fallback
    prompt_tokens = estimate_request_tokens(body)
    max_tokens = body.get("max_tokens")
    if isinstance(max_tokens, int) and not isinstance(max_tokens, bool) and max_tokens > 0:
        reserve = max_tokens
    else:
        reserve = config.reserve_tokens
    available = n_ctx - prompt_tokens - reserve
    if available < 32:
        return None
    block = await asyncio.to_thread(render_block, candidates, config.memory_char_budget)
    if block is None:
        return None
    counted = await upstream.count_tokens(block.text)
    memory_tokens = counted if counted is not None else estimate_tokens(block.text)
    if memory_tokens > available:
        ratio = available / memory_tokens if memory_tokens > 0 else 0.0
        new_budget = max(100, int(len(block.text) * ratio * 0.9))
        if new_budget >= len(block.text):
            new_budget = max(100, int(len(block.text) * 0.8))
        block = await asyncio.to_thread(render_block, candidates, new_budget)
        if block is None:
            return None
        counted = await upstream.count_tokens(block.text)
        memory_tokens = counted if counted is not None else estimate_tokens(block.text)
        if memory_tokens > available:
            return None
    return block


async def _send_chat_upstream(
    request: Request,
    body_bytes: bytes,
    user_text: str,
    conversation_hint: str | None,
    source_messages: list[Any],
    source_model: str | None,
) -> Response:
    app = request.app
    config: Config = app.state.config
    upstream: UpstreamClient = app.state.upstream
    store: MemoryStore = app.state.store
    extractor: MemoryExtractor = app.state.extractor
    url = _upstream_url(request)
    headers = _filter_request_headers(request, strip_content_length=True)
    if not any(key.lower() == "content-type" for key in headers):
        headers["Content-Type"] = "application/json"
    try:
        upstream_request = upstream.client.build_request(
            "POST",
            url,
            headers=headers,
            content=body_bytes,
            timeout=upstream.stream_timeout(),
        )
        response = await upstream.client.send(
            upstream_request,
            stream=True,
        )
    except Exception as exc:
        logger.warning("upstream chat request failed: %s", type(exc).__name__)
        return _json_error(502, "upstream unavailable", "upstream_error")

    response_headers = _filter_response_headers(response.headers)
    content_type = (response.headers.get("content-type") or "").lower()
    if "text/event-stream" in content_type:
        capture = AssistantCapture(max_chars=config.max_archive_chars)
        ok_status = 200 <= response.status_code < 300

        async def stream_with_archive() -> AsyncIterator[bytes]:
            try:
                async for chunk in response.aiter_raw():
                    capture.feed_bytes(chunk)
                    yield chunk
                capture.finish()
            except Exception:
                logger.warning("chat SSE relay interrupted")
                raise
            finally:
                await response.aclose()
            if ok_status:
                final_text = capture.visible_text()
                if final_text is not None:
                    await _archive_exchange(
                        store,
                        extractor,
                        user_text,
                        final_text,
                        conversation_hint,
                        source_messages,
                        source_model,
                    )

        return StreamingResponse(
            stream_with_archive(),
            status_code=response.status_code,
            headers=response_headers,
        )

    try:
        response_body = await response.aread()
    except Exception:
        logger.warning("failed reading upstream chat response")
        await response.aclose()
        return _json_error(502, "upstream response failed", "upstream_error")
    await response.aclose()
    if 200 <= response.status_code < 300 and "application/json" in content_type:
        final_text = extract_nonstream(response_body, config.max_archive_chars)
        if final_text is not None:
            await _archive_exchange(
                store,
                extractor,
                user_text,
                final_text,
                conversation_hint,
                source_messages,
                source_model,
            )
    return Response(
        content=response_body,
        status_code=response.status_code,
        headers=response_headers,
    )


async def _proxy_request(request: Request, body_override: bytes | None = None) -> Response:
    app = request.app
    upstream: UpstreamClient = app.state.upstream
    url = _upstream_url(request)
    headers = _filter_request_headers(
        request,
        strip_content_length=body_override is not None,
    )
    if body_override is not None:
        content: Any = body_override
    else:
        has_body = (
            request.headers.get("content-length") is not None
            or request.headers.get("transfer-encoding") is not None
        )
        content = request.stream() if has_body else None
    try:
        upstream_request = upstream.client.build_request(
            request.method,
            url,
            headers=headers,
            content=content,
            timeout=upstream.stream_timeout(),
        )
        response = await upstream.client.send(
            upstream_request,
            stream=True,
        )
    except Exception as exc:
        logger.warning("upstream proxy request failed: %s", type(exc).__name__)
        return _json_error(502, "upstream unavailable", "upstream_error")

    response_headers = _filter_response_headers(response.headers)

    async def relay() -> AsyncIterator[bytes]:
        try:
            async for chunk in response.aiter_raw():
                yield chunk
        finally:
            await response.aclose()

    return StreamingResponse(
        relay(),
        status_code=response.status_code,
        headers=response_headers,
    )


async def health_endpoint(request: Request) -> Response:
    upstream: UpstreamClient = request.app.state.upstream
    reachable, status, body, content_type = await upstream.health()
    return Response(
        content=body,
        status_code=status if reachable else 503,
        headers={"content-type": content_type},
    )


async def memory_healthz_endpoint(request: Request) -> Response:
    store: MemoryStore = request.app.state.store
    upstream: UpstreamClient = request.app.state.upstream
    db_ok = False
    try:
        db_ok = await asyncio.to_thread(store.health)
    except Exception:
        logger.exception("memory database health check failed")
    upstream_ok = False
    try:
        upstream_ok = await upstream.is_healthy()
    except Exception:
        logger.exception("upstream health check failed")
    payload = {
        "gateway": "ok",
        "db": "ok" if db_ok else "error",
        "upstream": "ok" if upstream_ok else "down",
    }
    return JSONResponse(
        payload,
        status_code=200 if (db_ok and upstream_ok) else 503,
    )


async def _handle_buffered_chat(request: Request) -> Response:
    config: Config = request.app.state.config
    try:
        raw_body = await _read_limited_body(request, config.max_body_bytes)
    except _BodyTooLarge:
        return _json_error(413, "request body too large")
    try:
        body = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return await _proxy_request(request, body_override=raw_body)
    if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
        return await _proxy_request(request, body_override=raw_body)
    original_messages = body["messages"]
    original_user_index = _find_last_user_index(original_messages)
    if original_user_index is None:
        return await _proxy_request(request, body_override=raw_body)
    last_user = original_messages[original_user_index]
    user_text = user_text_from_message(last_user)
    if not user_text.strip():
        return await _proxy_request(request, body_override=raw_body)
    query_text = user_query_text(last_user)
    conversation_hint = _header(request, "x-memory-conversation")
    raw_model = body.get("model")
    source_model = (
        raw_model if isinstance(raw_model, str) and raw_model.strip() else None
    )

    store: MemoryStore = request.app.state.store
    upstream: UpstreamClient = request.app.state.upstream
    extractor: MemoryExtractor = request.app.state.extractor

    try:
        await extractor.wait_idle(config.extract_wait_seconds)
    except Exception:
        logger.exception("waiting for memory extraction failed")

    working_messages = _insert_silent_policy(original_messages, config.silent_memory)
    working_user_index = _find_last_user_index(working_messages)
    if working_user_index is None:
        return await _proxy_request(request, body_override=raw_body)

    block: RenderedBlock | None = None
    try:
        candidates = await asyncio.to_thread(
            collect_candidates,
            store,
            original_messages,
            query_text,
            top_facts=config.top_facts,
            top_exchanges=config.top_exchanges,
            recent_auto_facts=config.recent_auto_facts,
            include_exchanges=config.inject_exchanges,
        )
        if candidates:
            guard_body = dict(body)
            guard_body["messages"] = working_messages
            block = await _build_memory_for_request(
                upstream,
                guard_body,
                candidates,
                config,
            )
    except Exception:
        logger.exception("memory retrieval or injection failed")
        block = None

    final_messages = list(working_messages)
    if block is not None:
        final_messages.insert(
            working_user_index,
            {"role": "system", "content": block.text},
        )
    if block is not None or config.silent_memory:
        injected_body = dict(body)
        injected_body["messages"] = final_messages
        try:
            out_bytes = json.dumps(
                injected_body,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        except (TypeError, ValueError):
            logger.exception("could not serialize memory-injected request")
            out_bytes = raw_body
    else:
        out_bytes = raw_body
    return await _send_chat_upstream(
        request,
        out_bytes,
        user_text,
        conversation_hint,
        original_messages,
        source_model,
    )


async def chat_endpoint(request: Request) -> Response:
    auth_error = _authorize(request)
    if auth_error is not None:
        return auth_error
    config: Config = request.app.state.config
    declared = _declared_length(request)
    if declared is None or declared > config.max_body_bytes:
        return await _proxy_request(request)
    gate: asyncio.Semaphore | None = None
    if declared > config.large_body_bytes:
        gate = request.app.state.large_body_gate
        await gate.acquire()
    try:
        return await _handle_buffered_chat(request)
    finally:
        if gate is not None:
            gate.release()


async def proxy_endpoint(request: Request) -> Response:
    auth_error = _authorize(request)
    if auth_error is not None:
        return auth_error
    return await _proxy_request(request)


async def facts_collection_endpoint(request: Request) -> Response:
    auth_error = _authorize(request)
    if auth_error is not None:
        return auth_error
    store: MemoryStore = request.app.state.store
    if request.method == "GET":
        limit = _int_query(request, "limit", 100, 1, 1000)
        offset = _int_query(request, "offset", 0, 0, 1_000_000)
        facts = await asyncio.to_thread(store.list_facts, limit, offset)
        return JSONResponse({"facts": facts})
    data = await _read_json_object(request)
    if data is None:
        return _json_error(400, "invalid JSON object")
    content = data.get("content")
    if not isinstance(content, str) or not content.strip():
        return _json_error(400, "content must be a non-empty string")
    key = data.get("key")
    pinned = data.get("pinned")
    source = data.get("source")
    if key is not None and not isinstance(key, str):
        return _json_error(400, "key must be a string or null")
    if pinned is not None and not isinstance(pinned, bool):
        return _json_error(400, "pinned must be a boolean or null")
    if source is not None and not isinstance(source, str):
        return _json_error(400, "source must be a string or null")
    try:
        fact = await asyncio.to_thread(
            store.upsert_fact,
            content,
            key=key,
            pinned=pinned,
            source=source,
        )
    except ValueError as exc:
        return _json_error(400, str(exc))
    return JSONResponse({"fact": fact})


async def fact_item_endpoint(request: Request) -> Response:
    auth_error = _authorize(request)
    if auth_error is not None:
        return auth_error
    store: MemoryStore = request.app.state.store
    try:
        fact_id = int(request.path_params["fact_id"])
    except (KeyError, ValueError):
        return _json_error(404, "fact not found")
    deleted = await asyncio.to_thread(store.delete_fact, fact_id)
    if not deleted:
        return _json_error(404, "fact not found")
    return JSONResponse({"deleted": True, "id": fact_id})


async def exchanges_collection_endpoint(request: Request) -> Response:
    auth_error = _authorize(request)
    if auth_error is not None:
        return auth_error
    store: MemoryStore = request.app.state.store
    limit = _int_query(request, "limit", 100, 1, 1000)
    offset = _int_query(request, "offset", 0, 0, 1_000_000)
    exchanges = await asyncio.to_thread(store.list_exchanges, limit, offset)
    return JSONResponse({"exchanges": exchanges})


async def exchange_item_endpoint(request: Request) -> Response:
    auth_error = _authorize(request)
    if auth_error is not None:
        return auth_error
    store: MemoryStore = request.app.state.store
    try:
        exchange_id = int(request.path_params["exchange_id"])
    except (KeyError, ValueError):
        return _json_error(404, "exchange not found")
    deleted = await asyncio.to_thread(store.delete_exchange, exchange_id)
    if not deleted:
        return _json_error(404, "exchange not found")
    return JSONResponse({"deleted": True, "id": exchange_id})


async def memory_search_endpoint(request: Request) -> Response:
    auth_error = _authorize(request)
    if auth_error is not None:
        return auth_error
    store: MemoryStore = request.app.state.store
    query = request.query_params.get("q", "")
    limit = _int_query(request, "limit", 8, 1, 100)
    tokens = tokenize_for_search(query)
    if not tokens:
        return JSONResponse({"facts": [], "exchanges": []})
    match = build_fts_match(tokens)
    facts = await asyncio.to_thread(store.search_facts, match, limit)
    exchanges = await asyncio.to_thread(store.search_exchanges, match, limit)
    return JSONResponse({"facts": facts, "exchanges": exchanges})


async def memory_stats_endpoint(request: Request) -> Response:
    auth_error = _authorize(request)
    if auth_error is not None:
        return auth_error
    store: MemoryStore = request.app.state.store
    stats = await asyncio.to_thread(store.stats)
    return JSONResponse(stats)


async def memory_export_endpoint(request: Request) -> Response:
    auth_error = _authorize(request)
    if auth_error is not None:
        return auth_error
    store: MemoryStore = request.app.state.store
    data = await asyncio.to_thread(store.export_data)
    return JSONResponse(data)


async def memory_import_endpoint(request: Request) -> Response:
    auth_error = _authorize(request)
    if auth_error is not None:
        return auth_error
    data = await _read_json_object(request)
    if data is None:
        return _json_error(400, "invalid JSON object")
    store: MemoryStore = request.app.state.store
    try:
        result = await asyncio.to_thread(store.import_data, data)
    except ValueError as exc:
        return _json_error(400, str(exc))
    return JSONResponse(result)


@asynccontextmanager
async def _lifespan(app: Starlette):
    try:
        yield
    finally:
        await app.state.extractor.close()
        await app.state.upstream.close()
        await asyncio.to_thread(app.state.store.close)


def create_app(config: Config) -> Starlette:
    if not config.allow_no_auth and not config.token:
        raise ValueError(
            "MEMORY_GATEWAY_TOKEN is required unless MEMORY_ALLOW_NO_AUTH=1 is set"
        )
    store = MemoryStore(config.db_path)
    upstream = UpstreamClient(
        config.upstream,
        probe_timeout=config.upstream_probe_timeout,
        stream_connect_timeout=config.stream_connect_timeout,
        props_ttl=config.props_refresh_seconds,
    )
    routes = [
        Route("/health", health_endpoint, methods=["GET"]),
        Route("/memory/healthz", memory_healthz_endpoint, methods=["GET"]),
        Route("/memory/facts", facts_collection_endpoint, methods=["GET", "POST"]),
        Route("/memory/facts/{fact_id:int}", fact_item_endpoint, methods=["DELETE"]),
        Route(
            "/memory/exchanges",
            exchanges_collection_endpoint,
            methods=["GET"],
        ),
        Route(
            "/memory/exchanges/{exchange_id:int}",
            exchange_item_endpoint,
            methods=["DELETE"],
        ),
        Route("/memory/search", memory_search_endpoint, methods=["GET"]),
        Route("/memory/stats", memory_stats_endpoint, methods=["GET"]),
        Route("/memory/export", memory_export_endpoint, methods=["GET"]),
        Route("/memory/import", memory_import_endpoint, methods=["POST"]),
        Route("/v1/chat/completions", chat_endpoint, methods=["POST"]),
        Route(
            "/{path:path}",
            proxy_endpoint,
            methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
        ),
    ]
    app = Starlette(routes=routes, lifespan=_lifespan)
    extractor = MemoryExtractor(config, store, upstream)
    app.state.config = config
    app.state.store = store
    app.state.upstream = upstream
    app.state.extractor = extractor
    app.state.large_body_gate = asyncio.Semaphore(1)
    if config.allow_no_auth:
        logger.warning("gateway authentication disabled by configuration")
    return app


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    config = Config.load()
    if not config.allow_no_auth and not config.token:
        raise SystemExit(
            "MEMORY_GATEWAY_TOKEN is not set. Fill it in "
            "~/.config/memory-gateway/gateway.env or set MEMORY_GATEWAY_TOKEN. "
            "For local testing only, MEMORY_ALLOW_NO_AUTH=1 disables authentication."
        )
    os.umask(0o077)
    app = create_app(config)
    import uvicorn

    uvicorn.run(
        app,
        host=config.bind,
        port=config.port,
        log_level="info",
        access_log=True,
    )
