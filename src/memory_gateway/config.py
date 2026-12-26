from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


DEFAULT_CONFIG_FILE = Path.home() / ".config" / "memory-gateway" / "gateway.env"
DEFAULT_DB_PATH = Path.home() / ".local" / "share" / "memory-gateway" / "memory.sqlite3"


def _parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return values
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if name:
            values[name] = value
    return values


def _as_bool(value: str | None, default: bool) -> bool:
    if value is None or value == "":
        return default
    lowered = value.strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    return default


def _as_int(value: str | None, default: int) -> int:
    if value is None or value == "":
        return default
    try:
        return int(value, 10)
    except ValueError:
        return default


@dataclass(frozen=True)
class Config:
    """Gateway configuration.

    Values are read from the process environment first, then from the optional
    env file at ``MEMORY_CONFIG`` or ``~/.config/memory-gateway/gateway.env``.
    """

    bind: str = "0.0.0.0"
    port: int = 1234
    upstream: str = "http://127.0.0.1:8181"
    db_path: Path = field(default_factory=lambda: Path.home() / ".local" / "share" / "memory-gateway" / "memory.sqlite3")
    token: str = ""
    allow_no_auth: bool = False
    memory_char_budget: int = 3000
    max_body_bytes: int = 256 * 1024 * 1024
    large_body_bytes: int = 8 * 1024 * 1024
    top_facts: int = 8
    top_exchanges: int = 8
    recent_auto_facts: int = 12
    reserve_tokens: int = 1024
    n_ctx_fallback: int = 32768
    props_refresh_seconds: int = 60
    max_archive_chars: int = 200_000
    auto_extract: bool = True
    inject_exchanges: bool = False
    silent_memory: bool = True
    extract_model: str = ""
    extract_max_tokens: int = 512
    extract_context_messages: int = 4
    extract_context_chars: int = 6000
    extract_existing_fact_limit: int = 30
    extract_existing_fact_chars: int = 220
    extract_max_items: int = 6
    extract_fact_max_chars: int = 500
    extract_timeout_seconds: float = 120.0
    extract_wait_seconds: float = 20.0
    upstream_probe_timeout: float = 5.0
    stream_connect_timeout: float = 10.0

    @classmethod
    def load(cls, config_path: str | os.PathLike[str] | None = None) -> "Config":
        if config_path is not None:
            path = Path(config_path).expanduser()
        else:
            env_path = os.environ.get("MEMORY_CONFIG", "").strip()
            path = Path(env_path).expanduser() if env_path else DEFAULT_CONFIG_FILE
        file_values = _parse_env_file(path)

        def get(name: str, default: str | None = None) -> str | None:
            env_value = os.environ.get(name)
            if env_value is not None and env_value != "":
                return env_value
            file_value = file_values.get(name)
            if file_value is not None and file_value != "":
                return file_value
            return default

        db_value = get("MEMORY_DB")
        db_path = Path(db_value).expanduser() if db_value else DEFAULT_DB_PATH
        return cls(
            bind=get("MEMORY_BIND", "0.0.0.0") or "0.0.0.0",
            port=_as_int(get("MEMORY_PORT"), 1234),
            upstream=(get("MEMORY_UPSTREAM", "http://127.0.0.1:8181") or "http://127.0.0.1:8181").rstrip("/"),
            db_path=db_path,
            token=get("MEMORY_GATEWAY_TOKEN", "") or "",
            allow_no_auth=_as_bool(get("MEMORY_ALLOW_NO_AUTH"), False),
            memory_char_budget=max(100, _as_int(get("MEMORY_CHAR_BUDGET"), 3000)),
            max_body_bytes=max(1024, _as_int(get("MEMORY_MAX_BODY_BYTES"), 256 * 1024 * 1024)),
            large_body_bytes=max(1024, _as_int(get("MEMORY_LARGE_BODY_BYTES"), 8 * 1024 * 1024)),
            top_facts=max(1, _as_int(get("MEMORY_TOP_FACTS"), 8)),
            top_exchanges=max(1, _as_int(get("MEMORY_TOP_EXCHANGES"), 8)),
            recent_auto_facts=max(0, _as_int(get("MEMORY_RECENT_AUTO_FACTS"), 12)),
            reserve_tokens=max(0, _as_int(get("MEMORY_RESERVE_TOKENS"), 1024)),
            n_ctx_fallback=max(1024, _as_int(get("MEMORY_N_CTX_FALLBACK"), 32768)),
            props_refresh_seconds=max(5, _as_int(get("MEMORY_PROPS_REFRESH_SECONDS"), 60)),
            max_archive_chars=max(1024, _as_int(get("MEMORY_MAX_ARCHIVE_CHARS"), 200_000)),
            auto_extract=_as_bool(get("MEMORY_AUTO_EXTRACT"), True),
            inject_exchanges=_as_bool(get("MEMORY_INJECT_EXCHANGES"), False),
            silent_memory=_as_bool(get("MEMORY_SILENT"), True),
            extract_model=get("MEMORY_EXTRACT_MODEL", "") or "",
            extract_max_tokens=max(32, _as_int(get("MEMORY_EXTRACT_MAX_TOKENS"), 512)),
            extract_context_messages=max(1, _as_int(get("MEMORY_EXTRACT_CONTEXT_MESSAGES"), 4)),
            extract_context_chars=max(200, _as_int(get("MEMORY_EXTRACT_CONTEXT_CHARS"), 6000)),
            extract_existing_fact_limit=max(1, _as_int(get("MEMORY_EXTRACT_EXISTING_FACTS"), 30)),
            extract_existing_fact_chars=max(60, _as_int(get("MEMORY_EXTRACT_EXISTING_CHARS"), 220)),
            extract_max_items=max(1, _as_int(get("MEMORY_EXTRACT_MAX_ITEMS"), 6)),
            extract_fact_max_chars=max(40, _as_int(get("MEMORY_EXTRACT_FACT_CHARS"), 500)),
            extract_timeout_seconds=max(1.0, float(_as_int(get("MEMORY_EXTRACT_TIMEOUT_MS"), 120000)) / 1000.0),
            extract_wait_seconds=max(0.0, float(_as_int(get("MEMORY_EXTRACT_WAIT_MS"), 20000)) / 1000.0),
            upstream_probe_timeout=max(1.0, float(_as_int(get("MEMORY_PROBE_TIMEOUT_MS"), 5000)) / 1000.0),
            stream_connect_timeout=max(1.0, float(_as_int(get("MEMORY_CONNECT_TIMEOUT_MS"), 10000)) / 1000.0),
        )
