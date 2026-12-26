from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import httpx


logger = logging.getLogger("memory_gateway.upstream")


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value > 0:
        return value
    if isinstance(value, float) and value.is_integer() and value > 0:
        return int(value)
    return None


def _find_n_ctx(obj: Any) -> int | None:
    if not isinstance(obj, dict):
        return None
    default_settings = obj.get("default_generation_settings")
    if isinstance(default_settings, dict):
        nested = _positive_int(default_settings.get("n_ctx"))
        if nested is not None:
            return nested
        nested = _find_n_ctx(default_settings)
        if nested is not None:
            return nested
    direct = _positive_int(obj.get("n_ctx"))
    if direct is not None:
        return direct
    for value in obj.values():
        if isinstance(value, dict):
            nested = _find_n_ctx(value)
            if nested is not None:
                return nested
    return None


class UpstreamClient:
    def __init__(
        self,
        base_url: str,
        *,
        probe_timeout: float = 5.0,
        stream_connect_timeout: float = 10.0,
        props_ttl: int = 60,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._probe_timeout = probe_timeout
        self._stream_connect_timeout = stream_connect_timeout
        self._props_ttl = float(props_ttl)
        self._n_ctx: int | None = None
        self._n_ctx_ts = 0.0
        self._n_ctx_lock = asyncio.Lock()
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(probe_timeout, connect=probe_timeout),
            trust_env=False,
            follow_redirects=False,
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
        )

    def stream_timeout(self) -> httpx.Timeout:
        return httpx.Timeout(
            connect=self._stream_connect_timeout,
            read=None,
            write=None,
            pool=self._stream_connect_timeout,
        )

    async def close(self) -> None:
        await self.client.aclose()

    async def health(self) -> tuple[bool, int, bytes, str]:
        try:
            response = await self.client.get(
                f"{self.base_url}/health",
                timeout=httpx.Timeout(self._probe_timeout, connect=self._probe_timeout),
            )
            content_type = response.headers.get("content-type", "application/json")
            return True, response.status_code, response.content, content_type
        except httpx.HTTPError:
            logger.warning("upstream health probe failed")
            return (
                False,
                503,
                b'{"status":"error","error":"upstream unreachable"}',
                "application/json",
            )

    async def is_healthy(self) -> bool:
        reachable, status, _, _ = await self.health()
        return reachable and 200 <= status < 300

    async def get_n_ctx(self, force: bool = False) -> int | None:
        now = time.monotonic()
        if not force and self._n_ctx is not None and now - self._n_ctx_ts < self._props_ttl:
            return self._n_ctx
        async with self._n_ctx_lock:
            now = time.monotonic()
            if not force and self._n_ctx is not None and now - self._n_ctx_ts < self._props_ttl:
                return self._n_ctx
            try:
                response = await self.client.get(
                    f"{self.base_url}/props",
                    timeout=httpx.Timeout(self._probe_timeout, connect=self._probe_timeout),
                )
                if response.status_code == 200:
                    ctx = _find_n_ctx(response.json())
                    if ctx is not None:
                        self._n_ctx = ctx
                        self._n_ctx_ts = time.monotonic()
            except (httpx.HTTPError, ValueError):
                logger.warning("upstream props probe failed")
            return self._n_ctx

    async def count_tokens(self, text: str) -> int | None:
        try:
            response = await self.client.post(
                f"{self.base_url}/tokenize",
                json={"content": text},
                timeout=httpx.Timeout(self._probe_timeout, connect=self._probe_timeout),
            )
            if response.status_code == 200:
                data = response.json()
                tokens = data.get("tokens") if isinstance(data, dict) else None
                if isinstance(tokens, list):
                    return len(tokens)
        except (httpx.HTTPError, ValueError):
            pass
        return None
