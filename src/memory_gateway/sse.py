from __future__ import annotations

import codecs
import json
from typing import Any


class SSEParser:
    """Incremental Server-Sent Events parser.

    ``feed`` accepts arbitrary byte chunks (including split UTF-8 sequences and
    split lines) and returns completed data payloads. Comments and non-data
    fields are ignored. Multi-line data fields are joined with newlines.
    """

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._buffer = ""
        self._data_lines: list[str] = []

    def _dispatch(self, events: list[str]) -> None:
        if self._data_lines:
            events.append("\n".join(self._data_lines))
            self._data_lines.clear()

    def _consume_line(self, line: str, events: list[str]) -> None:
        if line.endswith("\r"):
            line = line[:-1]
        if line == "":
            self._dispatch(events)
            return
        if line.startswith(":"):
            return
        field, sep, value = line.partition(":")
        if sep and value.startswith(" "):
            value = value[1:]
        if field == "data":
            self._data_lines.append(value)

    def _drain(self, events: list[str]) -> None:
        while True:
            newline = self._buffer.find("\n")
            if newline < 0:
                return
            line = self._buffer[:newline]
            self._buffer = self._buffer[newline + 1 :]
            self._consume_line(line, events)

    def feed(self, chunk: bytes) -> list[str]:
        if chunk:
            self._buffer += self._decoder.decode(chunk)
        events: list[str] = []
        self._drain(events)
        return events

    def finish(self) -> list[str]:
        events: list[str] = []
        self._buffer += self._decoder.decode(b"", final=True)
        self._drain(events)
        if self._buffer:
            line = self._buffer
            self._buffer = ""
            self._consume_line(line, events)
        self._dispatch(events)
        return events


class AssistantCapture:
    """Accumulate visible assistant content from an SSE chat response.

    Only choices[0].delta.content is collected. Reasoning fields, usage-only
    chunks, and tool-call deltas are ignored for storage. The capture is skipped
    for tool-call responses, non-stop finish reasons, empty answers, or answers
    longer than max_chars.
    """

    def __init__(self, max_chars: int) -> None:
        self.max_chars = max_chars
        self.parser = SSEParser()
        self._parts: list[str] = []
        self._length = 0
        self.overflow = False
        self.saw_tool_calls = False
        self.finish_reason: str | None = None
        self.saw_done = False

    def _append(self, text: str) -> None:
        if self.overflow:
            return
        if self._length + len(text) > self.max_chars:
            self.overflow = True
            self._parts.clear()
            self._length = 0
            return
        self._parts.append(text)
        self._length += len(text)

    def _handle(self, payload: str) -> None:
        stripped = payload.strip()
        if stripped == "[DONE]":
            self.saw_done = True
            return
        if not stripped:
            return
        try:
            chunk = json.loads(stripped)
        except json.JSONDecodeError:
            return
        if not isinstance(chunk, dict):
            return
        choices = chunk.get("choices")
        if not isinstance(choices, list) or not choices:
            return
        choice: Any = choices[0]
        if not isinstance(choice, dict):
            return
        delta = choice.get("delta")
        if isinstance(delta, dict):
            tool_calls = delta.get("tool_calls")
            if isinstance(tool_calls, list) and tool_calls:
                self.saw_tool_calls = True
            content = delta.get("content")
            if isinstance(content, str) and content:
                self._append(content)
        finish = choice.get("finish_reason")
        if finish is not None:
            self.finish_reason = str(finish)
            if self.finish_reason == "tool_calls":
                self.saw_tool_calls = True

    def feed_bytes(self, chunk: bytes) -> None:
        for payload in self.parser.feed(chunk):
            self._handle(payload)

    def finish(self) -> None:
        for payload in self.parser.finish():
            self._handle(payload)

    def visible_text(self) -> str | None:
        if self.overflow or self.saw_tool_calls:
            return None
        if self.finish_reason not in (None, "stop"):
            return None
        text = "".join(self._parts)
        return text if text.strip() else None


def extract_nonstream(body: bytes, max_chars: int) -> str | None:
    try:
        data = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    choice = choices[0]
    if not isinstance(choice, dict):
        return None
    if choice.get("finish_reason") not in (None, "stop"):
        return None
    message = choice.get("message")
    if not isinstance(message, dict):
        return None
    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        return None
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        return None
    if len(content) > max_chars:
        return None
    return content
