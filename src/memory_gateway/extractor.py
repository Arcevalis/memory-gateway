from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import re
from dataclasses import dataclass
from typing import Any

import httpx

from .config import Config
from .retrieval import clip_text, message_text_parts, user_text_from_message
from .store import MemoryStore
from .upstream import UpstreamClient


logger = logging.getLogger("memory_gateway.extractor")

EXTRACTION_MARKER = "MEMORY_GATEWAY_EXTRACTOR_V1"
EXTRACTION_SYSTEM_PROMPT = f"""[{EXTRACTION_MARKER}]
You maintain long-term memory for a personal assistant. Read the existing memories and recent conversation and decide what durable information should be remembered or forgotten for future conversations.

Return ONLY one JSON object, with no markdown fences and no prose, in this exact shape:
{{"remember":[{{"key":"short_snake_case_key","content":"self-contained fact in third person"}}],"forget":["existing_key"]}}

Rules:
- Save durable, useful information: user identity, stable preferences, relationships, projects, goals, constraints, decisions, important events, and explicit requests to remember something.
- An explicit user request to remember, save, or not forget something must be saved even if it seems small.
- Do not save small talk, transient questions, one-off answers, or the assistant's own reasoning, guesses, or tool output.
- Write each fact as a concise, self-contained statement. Replace pronouns with who they refer to.
- Reuse an existing key from the list below when updating that memory. Do not create a new key for the same fact.
- To update a fact, put the existing key in remember with the new content. Do not also put that key in forget.
- Use lowercase letters, digits, and underscores for keys, 2 to 60 characters.
- Put an existing key in forget only when the user explicitly asks to forget or remove that memory. Otherwise use an empty list.
- If nothing is worth remembering or forgetting, return {{"remember":[],"forget":[]}}.
"""


@dataclass(frozen=True)
class ExtractionJob:
    conversation: tuple[dict[str, str], ...]
    model: str | None


def build_visible_conversation(
    messages: list[Any],
    final_assistant_text: str,
    *,
    max_messages: int,
    max_chars: int,
) -> list[dict[str, str]]:
    """Build the visible user/assistant context for memory extraction."""
    entries: list[dict[str, str]] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role == "user":
            text = user_text_from_message(message)
        elif role == "assistant":
            if message.get("tool_calls"):
                continue
            text = "\n".join(message_text_parts(message)).strip()
        else:
            continue
        text = text.strip()
        if text:
            entries.append({"role": role, "content": text})
    final_text = final_assistant_text.strip()
    if final_text:
        if not (
            entries
            and entries[-1]["role"] == "assistant"
            and entries[-1]["content"] == final_text
        ):
            entries.append({"role": "assistant", "content": final_text})
    entries = entries[-max_messages:]
    selected: list[dict[str, str]] = []
    remaining = max_chars
    for entry in reversed(entries):
        if remaining <= 0:
            break
        content = entry["content"]
        if len(content) > remaining:
            content = clip_text(content, remaining)
        if not content:
            break
        selected.append({"role": entry["role"], "content": content})
        remaining -= len(content) + 8
    selected.reverse()
    return selected


def build_extraction_user_prompt(
    conversation: list[dict[str, str]],
    existing_facts: list[dict[str, Any]],
    *,
    existing_fact_chars: int,
) -> str:
    lines: list[str] = ["Existing memories (key -> content):"]
    keyed = [fact for fact in existing_facts if fact.get("key")]
    if keyed:
        for fact in keyed:
            content = clip_text(str(fact.get("content", "")), existing_fact_chars)
            lines.append(f"- {fact['key']}: {content}")
    else:
        lines.append("- (none)")
    lines.append("")
    lines.append("Recent conversation:")
    if conversation:
        for entry in conversation:
            lines.append(f"{entry['role'].upper()}: {entry['content']}")
    else:
        lines.append("USER: (no visible conversation)")
    lines.append("")
    lines.append("Return the memory update JSON now.")
    return "\n".join(lines)


def parse_extraction_update(content: str | None) -> dict[str, list[Any]] | None:
    if not isinstance(content, str):
        return None
    text = content.strip()
    if not text:
        return None
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    remember = data.get("remember", [])
    forget = data.get("forget", [])
    if not isinstance(remember, list) or not isinstance(forget, list):
        return None
    return {"remember": remember, "forget": forget}


def normalize_memory_key(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    key = re.sub(r"[^a-z0-9_]+", "_", raw.strip().lower()).strip("_")
    key = key[:60]
    if len(key) < 2:
        return None
    return key


def apply_extraction_update(
    store: MemoryStore,
    update: dict[str, list[Any]],
    config: Config,
) -> dict[str, int]:
    forget_keys: set[str] = set()
    for raw in update.get("forget", []):
        key = normalize_memory_key(raw)
        if key:
            forget_keys.add(key)

    remember_items: list[tuple[str, str]] = []
    remembered_keys: set[str] = set()
    for item in update.get("remember", [])[: config.extract_max_items]:
        if not isinstance(item, dict):
            continue
        content = item.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        content = clip_text(content.strip(), config.extract_fact_max_chars)
        key = normalize_memory_key(item.get("key"))
        if key is None:
            digest = hashlib.sha256(content.encode("utf-8", errors="surrogatepass")).hexdigest()
            key = f"auto_{digest[:12]}"
        remember_items.append((key, content))
        remembered_keys.add(key)

    remembered = 0
    for key, content in remember_items:
        store.upsert_fact(content, key=key, pinned=None, source="auto")
        remembered += 1

    forgotten = 0
    for key in forget_keys:
        if key in remembered_keys:
            continue
        if store.delete_fact_by_key(key):
            forgotten += 1
    return {"remembered": remembered, "forgotten": forgotten}


def _response_content(response: httpx.Response) -> str | None:
    try:
        data = response.json()
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    choice = choices[0]
    if not isinstance(choice, dict):
        return None
    message = choice.get("message")
    if not isinstance(message, dict):
        return None
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts) if parts else None
    return None


class MemoryExtractor:
    """Single background worker that turns visible turns into curated facts.

    The worker is lazy: it starts on the first submitted job. It never sends
    extraction output to a client. Raw exchanges remain in the audit table.
    """

    def __init__(self, config: Config, store: MemoryStore, upstream: UpstreamClient) -> None:
        self.config = config
        self.store = store
        self.upstream = upstream
        self._queue: asyncio.Queue[ExtractionJob | None] | None = None
        self._idle: asyncio.Event | None = None
        self._worker: asyncio.Task[None] | None = None
        self._pending = 0
        self._closed = False

    def _ensure(self) -> None:
        if self._queue is None:
            self._queue = asyncio.Queue()
        if self._idle is None:
            self._idle = asyncio.Event()
            self._idle.set()

    def start(self) -> None:
        self._ensure()
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._run(), name="memory-extractor")

    def submit(self, conversation: list[dict[str, str]], model: str | None) -> None:
        if not self.config.auto_extract or self._closed or not conversation:
            return
        self._ensure()
        assert self._queue is not None and self._idle is not None
        self._pending += 1
        self._idle.clear()
        self._queue.put_nowait(
            ExtractionJob(conversation=tuple(conversation), model=model)
        )
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._run(), name="memory-extractor")

    async def _run(self) -> None:
        assert self._queue is not None
        while True:
            job = await self._queue.get()
            try:
                if job is None:
                    return
                await self._process(job)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("auto memory extraction failed")
            finally:
                self._queue.task_done()
                if job is not None:
                    self._pending = max(0, self._pending - 1)
                    if self._pending == 0 and self._idle is not None:
                        self._idle.set()

    async def _process(self, job: ExtractionJob) -> None:
        if not job.conversation:
            return
        model = (job.model or self.config.extract_model or "").strip()
        if not model:
            logger.warning("memory extraction skipped: no model available")
            return
        existing_facts = await asyncio.to_thread(
            self.store.list_facts,
            self.config.extract_existing_fact_limit,
        )
        user_prompt = build_extraction_user_prompt(
            list(job.conversation),
            existing_facts,
            existing_fact_chars=self.config.extract_existing_fact_chars,
        )
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "temperature": 0,
            "max_tokens": self.config.extract_max_tokens,
            "chat_template_kwargs": {
                "enable_thinking": False,
                "reasoning_effort": "off",
            },
        }
        try:
            response = await self.upstream.client.post(
                f"{self.upstream.base_url}/v1/chat/completions",
                json=payload,
                timeout=httpx.Timeout(
                    self.config.extract_timeout_seconds,
                    connect=self.config.stream_connect_timeout,
                ),
            )
        except httpx.HTTPError:
            logger.warning("memory extraction request failed")
            return
        if response.status_code != 200:
            logger.warning("memory extraction returned HTTP %s", response.status_code)
            return
        content = _response_content(response)
        update = parse_extraction_update(content)
        if update is None:
            logger.warning("memory extraction returned invalid JSON")
            return
        counts = await asyncio.to_thread(
            apply_extraction_update,
            self.store,
            update,
            self.config,
        )
        if counts["remembered"] or counts["forgotten"]:
            logger.info(
                "auto memory update: remembered=%d forgotten=%d",
                counts["remembered"],
                counts["forgotten"],
            )

    async def wait_idle(self, timeout: float | None = None) -> None:
        if self._pending <= 0:
            return
        self._ensure()
        assert self._idle is not None
        wait_for = self.config.extract_wait_seconds if timeout is None else timeout
        if wait_for <= 0:
            return
        try:
            await asyncio.wait_for(self._idle.wait(), timeout=wait_for)
        except asyncio.TimeoutError:
            logger.warning("timed out waiting for memory extraction")

    async def close(self) -> None:
        self._closed = True
        worker = self._worker
        self._ensure()
        assert self._queue is not None
        if worker is None:
            return
        self._queue.put_nowait(None)
        try:
            await asyncio.wait_for(worker, timeout=5.0)
        except asyncio.TimeoutError:
            worker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await worker
        self._worker = None
