<div align="center">

# Memory Gateway

**Long-term memory for any OpenAI-compatible chat server**

A lightweight Rust service that sits between your client and an OpenAI-compatible
model server. It recalls relevant facts before each chat turn, streams replies
back byte-for-byte, archives completed exchanges, and learns durable facts in a
hidden background pass. No Python, no second model, no embeddings, no cloud.

[![Rust](https://img.shields.io/badge/Rust-1.100%2B-111111.svg?logo=rust&logoColor=white&labelColor=0A1020&color=0066FF)](https://www.rust-lang.org)
[![Axum](https://img.shields.io/badge/Axum-0.8-111111.svg?labelColor=0A1020&color=0066FF)](https://github.com/tokio-rs/axum)
[![SQLite](https://img.shields.io/badge/SQLite-FTS5%20porter-111111.svg?logo=sqlite&logoColor=white&labelColor=0A1020&color=0066FF)](https://www.sqlite.org/fts5.html)
[![Version](https://img.shields.io/badge/Version-0.2.0-111111.svg?labelColor=0A1020&color=0066FF)]()
[![License](https://img.shields.io/badge/License-MIT-111111.svg?labelColor=0A1020&color=0066FF)]()

</div>

> **Server** `memory-gateway` | **Admin CLI** `memctl` | **SQLite schema v2** | **Rust 1.100+**

## Why Memory Gateway

- **Your model, your memory.** The same chat model drives recall and extraction.
  There is no second model, no embedding index, and no external memory service.
- **Drop-in for existing clients.** It listens on the port clients already use
  (1234), adds memory only to `POST /v1/chat/completions`, and proxies everything
  else unchanged.
- **Facts first, audit second.** Curated facts are recalled by default. Raw
  user/assistant exchanges stay in SQLite for audit and extraction context and
  are not injected unless you opt in.
- **Local and small.** One native binary, one SQLite file, no Python or uv at
  runtime. The release gateway idles at roughly 10 MiB RSS and negligible CPU.

## Features

- **Memory injection.** Relevant facts are rendered into a bounded
  `<long_term_memory>` system message immediately before the final user message.
  Pinned facts come first, followed by BM25-ranked matches and recent
  auto-extracted facts.
- **Hidden extraction.** After a completed answer, one background job asks the
  same model for `remember`/`forget` updates. Existing keys are reused for
  updates, explicit forgets are honored, and remember wins when both appear for
  the same key. User messages are the evidence; assistant messages are context
  only, and question-shaped auto facts are discarded. The extraction output
  never reaches the client.
- **Silent by default.** A hidden `<memory_policy>` instruction asks the
  assistant not to discuss memory, saving, or forgetting. It is a prompt
  instruction, not a post-hoc output filter.
- **Repeated-question guard.** When earlier assistant turns in the supplied chat
  history contain questions, a hidden `<conversation_guard>` asks the model not
  to repeat or rephrase them. A stronger reminder is used when the same
  normalized question appears in two recent assistant turns; that reminder also
  asks the model to end with a statement instead of a question. It scans up to
  eight recent assistant turns of visible text, ignores reasoning and tool
  calls, and does not copy that text into the guard message.
- **Streaming preserved.** SSE responses are relayed chunk-by-chunk while a
  copy is parsed for archiving. Only visible `choices[0].delta.content` is
  captured; reasoning fields, tool calls, usage-only chunks, and partial
  responses are ignored.
- **Archive rules.** Only final non-empty answers with `finish_reason` absent or
  `stop` and no tool calls are archived, up to `MEMORY_MAX_ARCHIVE_CHARS`.
  Tool loops archive only the final answer, paired once with the latest user
  message.
- **Context guard.** `/props` supplies the server context size (cached), and
  `/tokenize` counts the rendered memory block when available. The block is
  trimmed or skipped if it does not fit the prompt plus completion reserve.
- **Facts and exchanges in SQLite.** External-content FTS5 tables with Porter
  stemming for facts and `unicode61` for exchanges, maintained by triggers.
  WAL, `synchronous=NORMAL`, busy timeout, foreign keys, owner-only permissions.
- **Admin API and `memctl`.** Read, search, add, update, pin, delete, export, and
  import facts and exchanges over authenticated HTTP or the CLI.
- **Transparent proxy.** Every other method and path is streamed to the upstream
  with headers filtered, request bodies preserved, and upstream statuses such as
  404 passed through.
- **Rust-only test suite.** All earlier Python behaviors are covered in Rust,
  plus streaming/cancellation, concurrency, compression, migration, config, and
  production-schema compatibility tests.

## Install

**Requires Linux, Bash, `curl`, and a Rust toolchain (1.100.1 or newer).** A C
compiler is needed to build the bundled SQLite. No system SQLite, Python, or uv
is required at runtime.

```bash
CARGO_BUILD_JOBS=4 cargo build --release --locked
```

This produces `target/release/memory-gateway` and `target/release/memctl`.
`run_gateway.sh` builds the release binary when it is missing or stale, then
`exec`s it with `umask 077`. It uses `CARGO_BUILD_JOBS` (default `4`) and never
starts or stops the model server. Logs go to stderr, honor `RUST_LOG`, and use
ANSI color only when stderr is a terminal. INFO covers lifecycle, extraction
summaries, warnings, and errors; per-request access lines are DEBUG.

Create a token on first run:

```bash
mkdir -p ~/.config/memory-gateway
printf 'MEMORY_GATEWAY_TOKEN=%s\n' \
  "$(od -An -N32 -tx1 /dev/urandom | tr -d ' \n')" \
  > ~/.config/memory-gateway/gateway.env
chmod 600 ~/.config/memory-gateway/gateway.env
```

Start your model server (or any compatible upstream), then start the gateway:

```bash
./run_gateway.sh
```

The gateway listens on `0.0.0.0:1234` and forwards to
`http://127.0.0.1:8181` by default. Both are configurable; see
[Configuration](#configuration).

## Upstream Setup

Memory Gateway works with any server that speaks the OpenAI chat-completions API
and accepts a `system` message before the latest user message. The upstream
should support:

- `POST /v1/chat/completions`, both streaming SSE and non-streaming JSON.
- `GET /props` to report the context size (`default_generation_settings.n_ctx`
  or a nested/direct `n_ctx`); optional, with a fallback setting.
- `POST /tokenize` with `{"content": "..."}`; optional, used to count the memory
  block.
- Streaming responses that carry `choices[0].delta.content` and
  `finish_reason`.
- For automatic extraction, `chat_template_kwargs` support to disable thinking
  (`enable_thinking: false`, `reasoning_effort: "off"`). If the server rejects
  that payload, extraction fails safely and the chat response is unaffected.
- For media turns, the upstream's own multimodal support. The gateway only
  stores `[image]`, `[video]`, and `[audio]` placeholders; base64 payloads are
  never archived.

Point the gateway at a different upstream with `MEMORY_UPSTREAM` (for example,
`http://127.0.0.1:8080`). The upstream client ignores proxy environment
variables, does not follow redirects, applies a connect timeout, and applies no
total read timeout to streaming generations.

### Client setup

Point any OpenAI-compatible client at the gateway's base URL
(`http://<gateway-host>:1234/v1`) and set its API key to the gateway token.

All routes except `GET`/`HEAD` `/health` and `/memory/healthz` require
`Authorization: Bearer <token>`, including `/props`, `/v1/models`, and
`/api/v0/models`. Clients must send the token on probe requests too. The gateway
strips the incoming `Authorization` header before forwarding upstream.

If a client cannot send an API key, `MEMORY_ALLOW_NO_AUTH=1` disables
authentication for all routes and logs a warning. Use it only on a trusted
local network.

## Recommended Models

Any OpenAI-compatible chat model works for streaming chat, proxying, archiving,
and explicit facts. Automatic extraction works best with an instruction-following
model that reliably emits small JSON and follows explicit remember/forget
requests.

| Setup | What it gives you |
| :--- | :--- |
| Any OpenAI-compatible chat model | Streaming relay, archive, explicit facts, recall |
| Instruction-following model that reliably emits JSON | Hidden remember/forget extraction |
| Server exposing `/props` and `/tokenize` | Best context-guard accuracy and budget trimming |

- **No second model.** Extraction uses the request's `model` unless
  `MEMORY_EXTRACT_MODEL` is set.
- **Thinking models.** Extraction sends `chat_template_kwargs` to turn thinking
  off. Chat requests are forwarded with their original fields, including
  `reasoning_content` and `chat_template_kwargs`, so the upstream template can
  re-render prior reasoning.
- **Long context.** The context guard prefers the server's reported `n_ctx` and
  `/tokenize` count, and falls back to `MEMORY_N_CTX_FALLBACK` and a conservative
  token estimate.
- **Extraction quality.** Auto-extracted facts are model output and can be
  wrong, stale, or missed. The extractor treats user messages as evidence and
  assistant messages as context only, rejects question-shaped auto facts, and
  shows existing facts at their full default length so conditions are
  preserved. Inspect and correct them with `memctl` or the admin API; the raw
  exchange remains available for audit.

## Build from Source

From the repository root:

```bash
# Release binaries (bounded parallel jobs keep compile memory in check)
CARGO_BUILD_JOBS=4 cargo build --release --locked

# Formatting and lint gates
cargo fmt --check
CARGO_BUILD_JOBS=4 cargo clippy --all-targets --locked -- -D warnings

# Full test suite
CARGO_BUILD_JOBS=4 cargo test --all-targets --locked
```

`--locked` builds against the committed `Cargo.lock`. The release binary is
`target/release/memory-gateway`; `target/release/memctl` is the admin CLI.
`/target/` and other build directories are ignored by Git.

The tests are Rust-only. They use temporary SQLite databases, synthetic data,
and a Rust mock upstream with real HTTP listeners. Migration tests include a
schema-only production fixture and a read-only-copy compatibility check; no
live fact or exchange content is used as test input or logged.

<details>
<summary><b>Project structure</b></summary>

- **`src/`**: the library, server binary, and CLI
  - `app.rs`: axum router, auth, admin API, chat injection/archive, streaming proxy
  - `config.rs`: env/env-file configuration, defaults, validation
  - `store.rs`: SQLite schema, migrations, facts/exchanges, FTS5, export/import
  - `retrieval.rs`: tokenizing, ranking, dedupe, prompt rendering
  - `sse.rs`: incremental SSE parser and visible-answer capture
  - `extractor.rs`: hidden prompts, update parsing, background extraction worker
  - `question_guard.rs`: visible-history question detection and guard prompts
  - `upstream.rs`: upstream client, `/health`, `/props`, `/tokenize` probes
  - `lib.rs`, `main.rs`, `bin/memctl.rs`
- **`tests/`**: Rust integration tests, mock upstream/gateway harness in
  `tests/common/`, and schema fixtures in `tests/fixtures/`
- **`run_gateway.sh`**: foreground launcher that builds if needed and execs the
  release binary
- **`README.md`**, **`Cargo.toml`**, **`Cargo.lock`**

</details>

## Configuration

Configuration comes from the process environment first, then the env file
(`MEMORY_CONFIG`, default `~/.config/memory-gateway/gateway.env`), then built-in
defaults. The env file is plain `KEY=value` with `export ` prefixes, `#`
comments, and matching single/double quotes allowed; missing or unreadable files
are treated as empty. Keep it mode `0600`. `run_gateway.sh` computes the default
path as `${XDG_CONFIG_HOME:-$HOME/.config}/memory-gateway/gateway.env` and
exports `MEMORY_CONFIG`.

A token is mandatory unless `MEMORY_ALLOW_NO_AUTH=1`. The gateway exits at
startup with an explanatory message if authentication is enabled and the token
is empty, and logs a warning when authentication is disabled.

Defaults:

| Variable | Default | Purpose |
| --- | --- | --- |
| `MEMORY_CONFIG` | `~/.config/memory-gateway/gateway.env` | Env file path (read from the process environment only). |
| `MEMORY_BIND` | `0.0.0.0` | Listen address for LAN clients. |
| `MEMORY_PORT` | `1234` | Gateway port; must fit an unsigned 16-bit port. |
| `MEMORY_UPSTREAM` | `http://127.0.0.1:8181` | Model server base URL (trailing slashes stripped). |
| `MEMORY_DB` | `~/.local/share/memory-gateway/memory.sqlite3` | SQLite database path. |
| `MEMORY_GATEWAY_TOKEN` | empty | Bearer token for all non-health routes. |
| `MEMORY_ALLOW_NO_AUTH` | `0` | Set to `1` only for trusted local testing. |
| `MEMORY_CHAR_BUDGET` | `3000` | Total memory message character cap (minimum 100). |
| `MEMORY_MAX_BODY_BYTES` | `268435456` (256 MiB) | Chat bodies up to this size with a known content-length are eligible for memory and archive (minimum 1024). |
| `MEMORY_LARGE_BODY_BYTES` | `8388608` (8 MiB) | Bodies above this share a single large-parse gate (minimum 1024). |
| `MEMORY_TOP_FACTS` | `8` | Query-relevant facts (pinned and recent auto facts are additional; minimum 1). |
| `MEMORY_TOP_EXCHANGES` | `8` | Query-relevant exchanges when raw fallback is enabled (minimum 1). |
| `MEMORY_RECENT_AUTO_FACTS` | `12` | Recent `source=auto` facts always considered before the budget cut (minimum 0). |
| `MEMORY_RESERVE_TOKENS` | `1024` | Completion reserve when the request has no positive `max_tokens` (minimum 0). |
| `MEMORY_N_CTX_FALLBACK` | `32768` | Context size used only if `/props` does not provide one (minimum 1024). |
| `MEMORY_PROPS_REFRESH_SECONDS` | `60` | `/props` context-size cache lifetime (minimum 5). |
| `MEMORY_MAX_ARCHIVE_CHARS` | `200000` | Answers longer than this (Unicode characters) are not archived (minimum 1024). |
| `MEMORY_AUTO_EXTRACT` | `1` | Run the hidden model extraction pass after completed answers. |
| `MEMORY_INJECT_EXCHANGES` | `0` | `0` keeps raw exchanges audit-only; `1` restores transcript fallback. |
| `MEMORY_SILENT` | `1` | Inject the hidden instruction not to discuss memory or saving. |
| `MEMORY_QUESTION_GUARD` | `1` | Inject a hidden guard when recent assistant turns contain questions; `0` disables it. |
| `MEMORY_EXTRACT_MODEL` | empty | Model used for extraction; empty uses the request's `model`. |
| `MEMORY_EXTRACT_MAX_TOKENS` | `512` | Extraction output limit (minimum 32). |
| `MEMORY_EXTRACT_CONTEXT_MESSAGES` | `4` | Visible user/assistant messages sent to the extractor (minimum 1). |
| `MEMORY_EXTRACT_CONTEXT_CHARS` | `6000` | Character budget for extraction conversation context (minimum 200). |
| `MEMORY_EXTRACT_EXISTING_FACTS` | `30` | Existing keyed facts included so keys can be reused (minimum 1). |
| `MEMORY_EXTRACT_EXISTING_CHARS` | `500` | Per-existing-fact cap in the extraction prompt (minimum 60). |
| `MEMORY_EXTRACT_MAX_ITEMS` | `6` | Maximum remembered items applied from one extraction (minimum 1). |
| `MEMORY_EXTRACT_FACT_CHARS` | `500` | Per-fact character cap (minimum 40). |
| `MEMORY_EXTRACT_TIMEOUT_MS` | `120000` | Extraction upstream total timeout (minimum 1000). |
| `MEMORY_EXTRACT_WAIT_MS` | `20000` | Maximum wait for pending archive/extraction before a new chat retrieves facts (minimum 0). |
| `MEMORY_PROBE_TIMEOUT_MS` | `5000` | Health/props/tokenize probe timeout (minimum 1000). |
| `MEMORY_CONNECT_TIMEOUT_MS` | `10000` | Upstream connect timeout (minimum 1000). |

Booleans accept `1`, `true`, `yes`, `on` and `0`, `false`, `no`, `off`
(case-insensitive, surrounding whitespace ignored); anything else uses the
default. Integers accept surrounding whitespace, an optional sign, and digit
underscores; invalid values use the default. Values below a setting's minimum
are clamped. Timeouts are read as integer milliseconds and clamped after
conversion to seconds. `MEMORY_DB` and `MEMORY_CONFIG` expand a leading `~`.

`MEMORY_INJECT_EXCHANGES=1` restores transcript fallback; the default is curated
facts only. `MEMORY_AUTO_EXTRACT=0` disables model-driven extraction and leaves
explicit facts and optional raw recall.
`MEMORY_QUESTION_GUARD=0` disables the repeated-question guard while leaving
memory extraction and injection unchanged.

## HTTP API

Validation, authentication, not-found, and upstream errors from the gateway's own
handlers use JSON of the form:

```json
{"error": {"message": "...", "type": "gateway_error"}}
```

The types are `gateway_error` (validation/admin), `authentication_error` (401),
and `upstream_error` (502). Unauthorized responses also carry
`WWW-Authenticate: Bearer`. Unexpected internal failures return a plain 500
`Internal Server Error`, and `TRACE`/`CONNECT` return a plain 405. Health `GET`
routes also accept `HEAD` with the body suppressed.

### Health (unauthenticated)

| Method | Path | Behavior |
| --- | --- | --- |
| `GET` | `/health` | Proxies upstream `/health`: status, body, and content-type are passed through. Returns 503 with `{"status":"error","error":"upstream unreachable"}` when unreachable. |
| `GET` | `/memory/healthz` | Returns `gateway` (`ok`), `db` (`ok`/`error`), and `upstream` (`ok`/`down`). Status is 200 only when both database and upstream are healthy. |

### Chat completions (authenticated)

`POST /v1/chat/completions` is the only route with memory injection, archive, and
extraction behavior. A request is eligible only when its `Content-Length` is
known and at most `MEMORY_MAX_BODY_BYTES`, its body parses as a JSON object with
a `messages` list, there is a `user` message, and the latest user message has
non-empty visible text.

Ineligible chat requests are proxied unchanged: unknown-length/chunked bodies,
bodies over the cap, invalid or non-object JSON, and chat payloads with no usable
user text. A body declared within the cap whose actual streamed bytes exceed it
returns 413 `request body too large`. Bodies declared above
`MEMORY_LARGE_BODY_BYTES` share one parse permit.

For an eligible turn the gateway:

1. waits (bounded by `MEMORY_EXTRACT_WAIT_MS`) for in-flight archive finalization
   and pending extraction;
2. inserts the silent-memory policy when enabled, builds the question guard when
   enabled from the original client messages, and retrieves candidates from
   facts (plus exchanges when enabled);
3. renders the memory block within `MEMORY_CHAR_BUDGET` and checks it with the
   context guard;
4. injects the question guard and the memory block before the latest user
   message, keeping the memory block immediately before that message, and
   re-serializes the body when the policy, guard, or block is present;
5. forwards the request with hop-by-hop headers, `Host`, `Authorization`, and
   incoming `Accept-Encoding` stripped, sends `Accept-Encoding: identity`, and
   recomputes `Content-Length`.

All other request fields are preserved, including `tools`, tool calls,
multimodal content, reasoning fields, `chat_template_kwargs`, sampling settings,
and unknown fields. When no modification is needed, the original bytes are
forwarded.

The upstream response is relayed with its status preserved. Hop-by-hop headers
and upstream `Content-Length`/`Content-Encoding` are stripped; buffered
non-streaming chat responses get a freshly computed `Content-Length`. Buffered
reads (non-streaming chat, `/health`, `/props`, `/tokenize`, extraction) decode
gzip/deflate bodies like httpx; raw streaming relay paths keep upstream bytes
untouched.

- **Streaming (`text/event-stream`).** Bytes are relayed to the client unchanged
  while an incremental parser observes them. Only visible
  `choices[0].delta.content` is captured; reasoning, tool-call deltas,
  usage-only chunks, and `[DONE]` are not stored. Archiving happens after normal
  upstream EOF only, for 2xx responses.
- **Non-streaming JSON.** The body is read fully, archived under the same
  visibility rules, and returned exactly. A 2xx `application/json` response is
  archived when `choices[0].message.content` is a non-empty string with
  `finish_reason` absent or `stop`, no tool calls, and length at most
  `MEMORY_MAX_ARCHIVE_CHARS`.
- **Not archived.** Responses with tool calls, empty/whitespace-only content, a
  `finish_reason` other than `stop` (including `length` and `tool_calls`),
  over-limit answers, client cancellation before EOF, upstream errors, non-2xx
  responses, and broken streams. Tool-loop intermediates create no rows; the
  final answer is paired once with the original latest user message.
- **Metadata.** An optional `X-Memory-Conversation` header is trimmed, clipped to
  256 characters, and stored on the archived exchange. It is not used for
  routing.
- **Upstream errors.** Send/connect failures and non-stream body read failures
  return 502 with `type: "upstream_error"`. Archive and extraction failures are
  logged and never fail the client response.

### Admin API (authenticated)

| Method | Path | Behavior |
| --- | --- | --- |
| `GET` | `/memory/facts?limit=100&offset=0` | Lists facts ordered pinned first, then `updated_at` and `id` descending. `limit` 1-1000, `offset` 0-1,000,000. Returns `{"facts": [...]}`. |
| `POST` | `/memory/facts` | Creates/updates a fact. JSON: content (required), optional `key`, `pinned`, `source`. Empty/whitespace content is 400. A keyed upsert replaces content and preserves existing `pinned`/`source` unless supplied. Returns `{"fact": {...}}`. |
| `DELETE` | `/memory/facts/{id}` | Deletes a fact; returns `{"deleted": true, "id": <id>}` or 404 `fact not found`. |
| `GET` | `/memory/exchanges?limit=100&offset=0` | Lists exchanges ordered `created_at` and `id` descending. Returns `{"exchanges": [...]}`. |
| `DELETE` | `/memory/exchanges/{id}` | Deletes an exchange; returns `{"deleted": true, "id": <id>}` or 404 `exchange not found`. |
| `GET` | `/memory/search?q=...&limit=8` | FTS search over facts and exchanges. `limit` 1-100 per list. Returns facts/exchanges with BM25 `rank`; an empty query returns empty lists. |
| `GET` | `/memory/stats` | Returns `{"facts", "pinned_facts", "exchanges", "db_bytes", "schema_version": 2}`. |
| `GET` | `/memory/export` | Returns `{"version": 1, "exported_at": <unix seconds>, "facts": [...], "exchanges": [...]}` ordered by `id` ascending. |
| `POST` | `/memory/import` | Imports an export payload; returns `{"facts": imported_facts, "exchanges": imported_exchanges}`. Invalid JSON or items return 400. |

Import applies items one at a time without a wrapping transaction, so items
already imported remain if a later item fails. Facts are upserted by key when
present, counted per item, and restore `pinned`, `source`, `created_at` and
`updated_at` when supplied. Exchanges restore `created_at` and
`conversation_hint`; only newly inserted exchanges are counted, so re-importing
the same pair is idempotent. `version` and `exported_at` are ignored.

### Transparent proxy

Every other method and path is a transparent streaming proxy, including
`/v1/completions`, `/v1/responses`, `/props`, `/v1/props`, `/v1/models`,
`/api/v0/models`, `/slots`, `/tokenize`, `/apply-template`, `/metrics`, and
unknown paths. Upstream statuses (including 404) and bodies pass through
unchanged. Request bodies are streamed through; hop-by-hop headers, `Host`,
`Authorization`, and incoming `Accept-Encoding` are stripped, and
`Accept-Encoding: identity` is sent. Response hop-by-hop headers and
`Content-Length`/`Content-Encoding` are stripped. Only `POST
/v1/chat/completions` is intercepted; other methods on that path, non-GET
requests to health routes, and unmatched admin methods fall through to the proxy
after authentication.

## Admin CLI

`target/release/memctl` reads the same configuration as the gateway and talks to
it over authenticated HTTP. The admin base URL is `MEMORY_ADMIN_URL` when set
(trimmed, trailing slashes removed); otherwise it is `http://<bind>:<port>` with
wildcard binds (`0.0.0.0`, `::`, empty) mapped to `127.0.0.1`. It sends the
bearer token unless `MEMORY_ALLOW_NO_AUTH=1`, ignores proxy environment
variables, uses a 30-second timeout, and does not follow redirects.

```bash
target/release/memctl add-fact "User prefers metric units." --key units --pinned
target/release/memctl add-fact "Temporary note" --key temp --unpinned --source manual
target/release/memctl list-facts
target/release/memctl list-facts --limit 200
target/release/memctl search "favorite color"
target/release/memctl list-exchanges --limit 20
target/release/memctl delete-fact 2
target/release/memctl delete-exchange 3
target/release/memctl stats
target/release/memctl export ~/memory-export.json
target/release/memctl import ~/memory-export.json
```

- `add-fact` accepts `--key`, `--pinned`/`--unpinned` (mutually exclusive), and
  `--source`. Omitting the pinned flag leaves an existing keyed fact's pinned
  state unchanged.
- `list-facts` defaults to `--limit 100`; `list-exchanges` defaults to 20;
  `search` defaults to `--limit 8`.
- Successful commands print pretty-printed JSON. `export` writes pretty JSON
  with a trailing newline, sets mode `0600`, and prints `wrote <path>`. `import`
  reads a JSON file with a leading `~` expanded.
- Errors go to stderr as `HTTP <status>: <detail>` or `request failed: ...`; the
  command exits 1. Missing items (404), unreadable/invalid files, and request
  failures all fail cleanly.

Explicit facts added here are injected on the next relevant turn. Model-extracted
facts appear in `list-facts` with `"source": "auto"`; pin, correct, or delete
them like any other fact. Clients can also call the admin API directly with the
bearer token.

## Migration, Backup and Rollback

### Schema versions

The database schema version is 2 (`PRAGMA user_version = 2`), reported as
`schema_version` by `/memory/stats`.

- A fresh database is created at v2.
- Opening a v1 database migrates it in place: the old fact triggers and FTS table
  are dropped, the v2 schema is applied, facts FTS is rebuilt with
  `porter unicode61` (so "like" matches "likes"), and `user_version` becomes 2.
  Facts and exchanges are preserved; exchange FTS and its triggers are left
  intact.
- Opening a v2 database is idempotent.
- A database newer than v2 is refused with
  `memory database schema version <version> is newer than supported 2`; the
  gateway fails to start rather than modify it.
- The previous commit (`e62045a`) already uses schema version 2 and the same
  data paths, so it can open a migrated database without conversion.

### Backup and restore

Stop the gateway before copying the database so the main file and any
`-wal`/`-shm` sidecars are consistent. Back up the database and config:

```bash
STAMP="$(date +%Y%m%d-%H%M%S)"
BACKUP="$HOME/memory-gateway-backups/$STAMP"
mkdir -p "$BACKUP"
chmod 700 "$BACKUP" "$HOME/memory-gateway-backups"
cp -a ~/.local/share/memory-gateway/memory.sqlite3* "$BACKUP"/
cp -a ~/.config/memory-gateway/gateway.env "$BACKUP"/
chmod 600 "$BACKUP"/*
```

If the `sqlite3` CLI is available, an online-safe alternative is:

```bash
sqlite3 ~/.local/share/memory-gateway/memory.sqlite3 \
  ".backup '$BACKUP/memory.sqlite3'"
```

Skip the database copy on a fresh install. Backups contain the token and memory
data; treat them as sensitive. After starting the new binary, check
`target/release/memctl stats` (expect `schema_version: 2`) and
`curl -sS http://127.0.0.1:1234/memory/healthz`.

To restore the exact pre-upgrade data, stop the gateway, remove the current
database and sidecars, copy the backup back, and restart:

```bash
rm -f ~/.local/share/memory-gateway/memory.sqlite3 \
      ~/.local/share/memory-gateway/memory.sqlite3-wal \
      ~/.local/share/memory-gateway/memory.sqlite3-shm
cp -a "$BACKUP"/memory.sqlite3* ~/.local/share/memory-gateway/
cp -a "$BACKUP/gateway.env" ~/.config/memory-gateway/gateway.env
```

Restoring discards facts or exchanges written after the backup was taken.

### Rollback to the previous Python commit

The previous implementation is commit `e62045a` ("Initial standalone memory
gateway"), kept in Git history. This is the only section that uses the old
Python/uv environment. Stop the gateway first.

```bash
git status --short
git switch -c python-rollback e62045a
# or: git checkout e62045a

uv sync
./run_gateway.sh
```

Rollback notes:

- **Same schema and data directory.** `e62045a` uses schema version 2, the same
  database path, config file, and token. No data conversion is required in
  either direction; facts and exchanges written by the Rust build are readable
  by the previous commit.
- **Same config.** Token, config, database, and model server are untouched by
  the checkout; only the gateway code/launchers change.
- **Queue loss.** The extraction queue is in memory. Jobs pending or in flight
  when the Rust gateway stops may be lost; their raw exchanges are already
  archived.
- **Exact pre-upgrade state.** Restore the backup as shown above before starting
  the previous commit if you need the exact historical data.
- **Returning to Rust.** Check out the Rust commit again, rebuild, and repeat the
  backup/start steps; schema migration is automatic.

### Purging memory

Stop the gateway, remove the database and sidecars, and restart. The next start
creates an empty v2 database:

```bash
rm -f ~/.local/share/memory-gateway/memory.sqlite3 \
      ~/.local/share/memory-gateway/memory.sqlite3-wal \
      ~/.local/share/memory-gateway/memory.sqlite3-shm
```

Then start the gateway and verify with `target/release/memctl stats`. This
leaves the token/config and clients' own chat history and API-key settings
untouched. Purging is irreversible; back up first if needed.

To remove only selected facts or audit rows, use `memctl delete-fact` /
`memctl delete-exchange` or the admin API. Saying "forget ..." in chat removes
the curated fact through extraction; the raw audit exchange remains until
deleted or purged.

## Performance Notes

- **Small footprint.** The release binary idles at roughly 10 MiB RSS and
  negligible CPU in local measurements (target: below 50 MiB). It loads no model
  weights and runs no Python.
- **Blocking SQLite.** All database work runs on blocking threads behind one
  serialized connection; HTTP handling and streaming stay asynchronous.
- **Raw streaming.** SSE and proxy responses relay upstream chunks as they
  arrive, without buffering the full generation. Known-length pass-through
  request bodies keep their declared `Content-Length`.
- **Bounded large bodies.** Chat bodies up to `MEMORY_MAX_BODY_BYTES` with a
  known length are eligible; larger or unknown-length bodies pass through
  without memory. Large eligible bodies share one parse permit.
- **Extraction cost.** Auto-extraction adds one hidden inference per archived
  answer, with thinking off and bounded output. A new chat waits up to
  `MEMORY_EXTRACT_WAIT_MS` for pending archive/extraction before recalling.
- **Prompt budget.** Fact blocks are capped by `MEMORY_CHAR_BUDGET`, clipped
  per item, and checked against context size and completion reserve; memory
  injection can re-prefill the latest exchange by design.
- **FTS.** Facts use the English Porter stemmer; non-English facts match more
  literally, while recent auto facts are still considered before the budget cut.

## Security and Privacy

- **Local by default.** The database is local SQLite; the default upstream is a
  loopback model server. There are no analytics, cloud APIs, embeddings, or
  external memory services.
- **Authentication.** Bearer auth protects every non-health route, including
  probes, the admin API, and the proxy. Comparisons are constant-time.
  `MEMORY_ALLOW_NO_AUTH=1` exists only for trusted local testing and logs a
  warning.
- **Permissions.** The database directory is created mode `0700`, the database
  file is set mode `0600`, and exports are written mode `0600`.
- **No TLS.** The gateway does not terminate TLS. Run it on a trusted LAN or put
  a TLS reverse proxy in front of it.
- **Logs.** INFO logs contain lifecycle, extraction summaries, warnings, and
  errors, not message content. DEBUG access logs contain method, path, status,
  and latency, not message content.
- **No moderation or filtering.** The memory path has no content filter,
  moderation, or refusal layer. The raw exchange is written directly to SQLite.
- **Sensitive data.** Exchanges and backups contain full conversation text;
  exports and backups are sensitive. There is no at-rest encryption. Auto
  facts are model output and should be reviewed with `memctl list-facts`.
- **Deletion.** Individual facts/exchanges can be deleted through the admin API
  or `memctl`; the admin API and natural-language "forget" are the deletion
  paths.

## Limitations

- Only `POST /v1/chat/completions` gets memory handling. Raw completions,
  Responses API, embeddings, and other endpoints pass through.
- Bodies with unknown length (for example chunked requests) or over
  `MEMORY_MAX_BODY_BYTES` pass through without injection or archiving.
- Media token counts are approximate: the context guard estimates text and tool
  schemas and counts the memory block with `/tokenize` when available. A
  media-heavy prompt near the context limit can be under-counted.
- Only curated facts are recalled by default. Raw exchanges remain audit data
  and are not injected unless `MEMORY_INJECT_EXCHANGES=1`.
- The extraction queue is in memory only. A hard stop or shutdown timeout can
  drop queued jobs; raw exchanges are archived before extraction is queued and
  are not automatically re-extracted later.
- The silent-memory policy is a prompt instruction, not an output filter. The
  model may still use an ordinary acknowledgement such as "Got it." Preserved
  `reasoning_content` can mention memory instructions if a client exposes it.
- The repeated-question guard is also a prompt instruction, not an output
  filter. Detection is lexical over the last eight visible assistant turns in
  client-supplied history, so semantic paraphrases are not detected, and no
  guard is added when a client omits earlier assistant turns. A legitimate
  repeat is suppressed only if the user explicitly asks for it.
- Single-user shared bank. Per-user or per-project banks, client-side memory UI,
  per-client tools, and export/import integrations are out of scope.
- Fact FTS uses the English Porter stemmer; non-English matching is more
  literal.
- The gateway is model-server agnostic but assumes OpenAI-compatible chat
  completions and, for best results, `/props` and `/tokenize`. If the server
  rejects extraction's thinking-off `chat_template_kwargs`, extraction is
  skipped safely.

## License

MIT.

---

<div align="center">

**Memory Gateway** | `memory-gateway` + `memctl` | built with Rust, Axum, Tokio, and SQLite FTS5

</div>
