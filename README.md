# Memory gateway

A small server-side evolving memory layer for an OpenAI-compatible
llama-server, implemented in Rust.

The gateway sits on the LAN port that clients already use (1234), forwards
everything to a loopback model server, and adds memory only to
`POST /v1/chat/completions`. For each chat turn it:

1. searches curated facts for relevant memories and injects a bounded
   `<long_term_memory>` system message immediately before the latest user
   message;
2. streams the upstream response back byte-for-byte while observing it;
3. archives the completed visible user/assistant pair in an audit table; and
4. in a hidden background pass, asks the same abliterated model to extract the
   durable facts worth remembering for future conversations.

The extraction output never reaches the client's visible reply. A hidden
silent-memory instruction also asks the assistant not to discuss memory,
saving, or forgetting. Only curated facts are recalled; raw exchanges are
audit data unless `MEMORY_INJECT_EXCHANGES=1` is explicitly set.

There is no second model, no new weights, no external memory service, and no
content filter or moderation in the memory path. The gateway is standalone: it
depends only on the model server it proxies to. See "Model and abliteration
policy" below.

## Layout

```text
memory-gateway/
  Cargo.toml                 # crate, binaries, dependencies
  Cargo.lock                 # locked dependency versions (used with --locked)
  README.md
  run_gateway.sh             # foreground launcher; builds release if needed
  deploy/qwen4/
    start_stack.sh           # optional host adapter: Qwen4 model + gateway
  src/
    lib.rs                   # module wiring
    main.rs                  # memory-gateway server binary
    app.rs                   # HTTP app: auth, proxy, memory injection, admin API
    config.rs                # environment / env-file configuration
    store.rs                 # SQLite schema, migrations, facts, exchanges, FTS5
    retrieval.rs             # tokenizing, candidate selection, prompt rendering
    extractor.rs             # hidden model-driven fact extraction worker
    sse.rs                   # incremental SSE parser and answer capture
    upstream.rs              # llama-server probes and HTTP client
    bin/
      memctl.rs              # admin CLI
  tests/                     # Rust integration tests
    common/
      mod.rs                 # mock llama-server upstream and gateway harness
    fixtures/
      production-schema-v2.sql  # schema-only production fixture (no live rows)
```

The gateway itself is client- and server-agnostic apart from its OpenAI and
llama-server probes. `deploy/qwen4/start_stack.sh` is an optional, host-specific
adapter for one Qwen4 installation; other deployments can start the upstream
themselves and use `run_gateway.sh`. It only manages a loopback upstream written
as `http://127.0.0.1:<port>`.

## How recall works

- The query is the latest user message's text parts. Media parts are archived
  as `[image]`, `[video]`, or `[audio]` placeholders and are never stored as
  base64. For the context-guard token estimate, overlong `data:` URLs are
  counted as `[media]` instead of their full length.
- Only `facts` are recalled. Facts marked pinned are always considered first,
  then query-relevant facts found with FTS5/BM25 (Porter stemming) with
  recency breaking ties, then recent model-extracted facts (`source=auto`) so a
  newly learned fact is available even when a later question uses different
  wording.
- Raw exchanges are retained for audit and extraction context, not injected by
  default. Setting `MEMORY_INJECT_EXCHANGES=1` restores exchange fallback.
- Candidates already present in the current request's messages are skipped so
  an ongoing conversation is not fed its own history back as memory.
- The whole memory block is capped (3000 characters by default) and individual
  items are clipped deterministically (600 characters for a fact, 400 for an
  exchange's user text, 600 for its assistant text). No block is added when no
  candidate fits or the context guard rejects it.
- Dates in the rendered block use the local server date as `[YYYY-MM-DD]`, with
  `unknown-date` when the timestamp is unavailable.
- The prompt has a context guard: it reads `/props`, estimates prompt tokens
  conservatively, counts the memory block with `/tokenize` when available, and
  trims or skips memory near the context limit. The context-size probe is
  cached for `MEMORY_PROPS_REFRESH_SECONDS`; `MEMORY_N_CTX_FALLBACK` is used if
  `/props` does not provide a context size.
- Two internal messages are added: a stable `<memory_policy>` instruction after
  any leading `system`/`developer` messages that tells the assistant to stay
  silent about memory, and the `<long_term_memory>` block before the last user
  message. Neither is visible to clients or archived. When
  `MEMORY_SILENT=0` and no memory block is added, the original request body is
  forwarded unchanged.

The memory block is one `system` message before the final `user` message. This
placement preserves the conversation prefix before the most recent exchange.
The most recent exchange still has to be re-prefilled on injected turns
because the client history does not contain the previous injected block; the
tradeoff is intentional, and the alternative (a changing top-level system
prompt) would invalidate the whole conversation cache.

## Automatic memory extraction

- After a completed final answer, the gateway queues a hidden extraction job.
  It runs on the same abliterated model with thinking disabled
  (`enable_thinking:false`, `reasoning_effort:"off"`), temperature 0 and no
  tools. It never streams to a client and is not archived.
- The extractor sees the last visible user/assistant messages (4 messages and
  6000 characters by default) and existing keyed facts (30 by default, 220
  characters each) so it can update a fact by reusing its key instead of
  duplicating it.
- The model returns a small JSON object:
  `{"remember":[{"key":"...","content":"..."}],"forget":["key"]}`.
  Explicit user requests such as "remember this" or "forget my locker code"
  are honored. Ordinary small talk is not saved. Explicitly removing a fact
  requires an existing key; updates use `remember` with the existing key.
- Remember and forget can appear for the same key when the model treats a
  correction as replacing an old fact. Remember wins for that key, so a
  correction updates the fact instead of deleting it.
- Saved facts use `source=auto`. Keys are normalized to lowercase
  `[a-z0-9_]`, trimmed to 60 characters, and need at least 2 characters. If a
  new fact has no usable key, the gateway derives an `auto_<hash>` key so it
  can still be managed. New facts are unpinned; a manual pin still works
  through the admin API.
- At most `MEMORY_EXTRACT_MAX_ITEMS` remembered items (6 by default) and
  `MEMORY_EXTRACT_FACT_CHARS` characters per fact (500 by default) are applied
  from one extraction.
- A new chat waits up to `MEMORY_EXTRACT_WAIT_MS` (20 seconds by default) for
  in-flight archive finalization and pending extraction jobs before retrieving
  facts. This keeps an immediately following question from missing the fact
  just learned. The wait is bounded and logs a warning if it expires.
- Extraction failures are logged and skipped. They never fail the user's chat
  response. The raw exchange remains in the audit table.
- `MEMORY_EXTRACT_MODEL` selects the extraction model; when empty, the request's
  `model` is used. If neither is non-empty, extraction is skipped with a
  warning.

The user can steer memory naturally by saying "remember ..." or "forget ...",
or explicitly with the admin API/CLI. The model decides what durable
information is worth keeping in other turns.

The extraction queue is in memory. Stopping the gateway can drop queued or
in-flight extraction jobs, but the raw exchange is archived first and remains
available for audit or later export.

## What is stored

- `facts`: curated memories from explicit user/admin writes and the hidden
  extractor. Fields: optional unique key, content, pinned flag, source
  (`auto` for extracted facts), and created/updated timestamps. A keyed upsert
  replaces content and preserves the pinned state and source unless explicitly
  changed.
- `exchanges`: raw completed user/assistant pairs kept for audit and extraction
  context. Fields: created time, optional `X-Memory-Conversation` hint, and a
  unique hash of the exact pair. Identical pairs are ignored on insert and keep
  the existing row. They are not recalled by default.
- FTS5 external-content tables for both, maintained by SQLite triggers. Facts
  use the `porter unicode61` tokenizer (English stemming); exchanges use
  `unicode61`.
- The SQLite connection uses WAL, `synchronous=NORMAL`, a 5 second busy
  timeout, and foreign keys enabled. The parent directory is created mode 0700
  when missing and the database file is set mode 0600.
- Automatic extraction and explicit facts are derived data; raw exchanges stay
  the source of truth for re-processing and audit. A natural-language "forget"
  deletes the curated fact, not the raw audit row.

Only visible final answers are stored. Reasoning fields (`reasoning_content`,
`reasoning`, `thinking`, `reasoning_details`), tool-call deltas and tool
results, and user media payloads (replaced by placeholders) are never stored.
Responses that use tools, are
empty, are cancelled or errored, have a `finish_reason` other than `stop`, or
exceed `MEMORY_MAX_ARCHIVE_CHARS` are not archived. Tool-loop intermediates
therefore produce no row; the final answer is paired with the original latest
user message once.

## Model and abliteration policy

- Automatic extraction is a generative memory path, so it runs on the existing
  abliterated model with thinking disabled. There is no new model download, no
  second server, no extra weights, and no external memory service; the gateway
  only adds a small hidden inference after a completed reply.
- The extraction prompt asks only for relevance and durable personal context;
  it does not apply a content filter, moderation, or refusal behavior. The raw
  archive is written directly to SQLite and cannot be refused or rewritten by
  a model.
- Derived facts can be wrong, stale, or missed. The user can inspect, update,
  pin, or delete them with `memctl`/the admin API; the raw archive is retained
  for audit. A natural-language "forget" removes the curated fact only.
- Any future consolidation or higher-level memory processing must still use an
  abliterated model; the raw archive remains the source of truth and must not
  be replaced by the only copy of an extracted fact.
- Local embedding models, if added later, do not need abliteration but must
  stay local. No cloud APIs and no moderation endpoints are used.

## Requirements

- Linux with Bash, `curl`, `setsid`, and `nohup` for the launcher scripts.
- A Rust toolchain with Cargo, Rust 1.100.1 or newer (edition 2024). A C
  compiler is needed to build the bundled SQLite; a system SQLite development
  package is not required. Outbound HTTPS upstreams use rustls; the default
  upstream is plain loopback HTTP.
- `od` and `tr` (coreutils) or `xxd` to generate the first-run token from
  `/dev/urandom`; no `openssl` is needed.
- A model server that supports OpenAI chat completions and accepts a `system`
  message before the latest user message. The gateway reads the context size
  from `/props` and counts tokens with `/tokenize` when those probes exist.
- The extraction pass sends `chat_template_kwargs` to disable thinking, as the
  current Qwen4 stack supports. If a future server rejects that request,
  extraction fails safely and the chat response is unaffected.
- No other language runtime or environment sync is required for the gateway,
  its launcher scripts, or its tests.

## Build

From the repository root:

```bash
cd /mnt/blue/memory-gateway
CARGO_BUILD_JOBS=4 cargo build --release --locked
```

- `--locked` builds against the committed `Cargo.lock` and fails instead of
  updating dependencies.
- `CARGO_BUILD_JOBS` bounds parallel compile jobs. `run_gateway.sh` defaults the
  bound to 4 when `CARGO_BUILD_JOBS` is unset; set it lower on memory-limited
  hosts.
- The build produces `target/release/memory-gateway` (server) and
  `target/release/memctl` (admin CLI).
- `/target/` is ignored by Git; never commit build output.

`run_gateway.sh` builds the release binary automatically when it is missing or
older than `Cargo.toml`, `Cargo.lock`, `build.rs` (if present), or anything
under `src/`. It runs:

```bash
cargo build --release --locked -j "${CARGO_BUILD_JOBS:-4}"
```

To force a rebuild, delete `target/release/memory-gateway` or tinker a source
file. To see build output, run the manual `cargo build` command above.

## Tests

The test suite is Rust-only. Run it with Cargo:

```bash
cd /mnt/blue/memory-gateway
cargo fmt --check
CARGO_BUILD_JOBS=4 cargo clippy --all-targets -- -D warnings
CARGO_BUILD_JOBS=4 cargo test
```

- Tests use temporary SQLite databases and synthetic data, plus a Rust-only
  mock llama-server upstream and in-process gateway harness in
  `tests/common/mod.rs`. They do not use live conversations, live facts, or
  the production database as a writable path.
- Coverage includes env-file precedence and clamping, SSE byte-split and
  invalid-UTF-8 parsing, FTS5/Porter storage and triggers, schema
  migration (fresh, v1 -> v2, idempotent v2, newer-version rejection),
  retrieval tokenization, Unicode clipping and prompt constants, upstream
  probes/TTL caching, extraction prompts and remember/forget semantics, the
  extraction queue, and end-to-end app behavior (auth, streaming relay,
  injection placement, archiving, tool/reasoning handling, context guard,
  large bodies, admin API, mock-upstream recall, and the `memctl` CLI).
- A migration test may copy an existing production database to a temporary
  file (never the original) to check schema version, SQLite integrity, and row
  counts. It does not read or assert live fact/exchange content and never
  modifies the original.
- Do not run the old test tooling; the Rust suite replaces it and requires no
  separate test environment.

## Running

### Foreground launcher

For debugging or for a user service, run the gateway alone in the foreground
against an already running model server:

```bash
cd /mnt/blue/memory-gateway
MEMORY_CONFIG=~/.config/memory-gateway/gateway.env ./run_gateway.sh
```

`run_gateway.sh`:

- resolves the project directory and the config path (`MEMORY_CONFIG`, or
  `${XDG_CONFIG_HOME:-$HOME/.config}/memory-gateway/gateway.env`);
- builds the release binary with Cargo if it is missing or stale, respecting
  `CARGO_BUILD_JOBS` (default 4) and `--locked`, and prints a clear error if
  Cargo is unavailable or the build fails;
- sets `umask 077`, exports `MEMORY_CONFIG`, and `exec`s
  `target/release/memory-gateway`; and
- never starts, stops, or inspects the model server.

The server binary also sets umask 077 itself, so the database and new files are
owner-only even when started without the wrapper. If the token is missing and
authentication is enabled, the binary exits with a message explaining how to
set `MEMORY_GATEWAY_TOKEN` or `MEMORY_ALLOW_NO_AUTH=1`.

Logging goes to stderr and is controlled by `RUST_LOG`. With `RUST_LOG` unset
the filter is `info,reqwest=warn,hyper=warn,hyper_util=warn,rustls=warn`.
Example:

```bash
RUST_LOG=debug ./run_gateway.sh
```

### Host adapter: deploy/qwen4/start_stack.sh

For the included Qwen4 host, the normal launch starts the model server on a
loopback port and the gateway on 1234:

```bash
bash /mnt/blue/memory-gateway/deploy/qwen4/start_stack.sh
# or: start_stack.sh --start
```

`--status` reports the model and gateway health and PID file state.
`--stop` stops only processes that belong to this stack. `-h`/`--help` prints
usage.

This script is a host-specific adapter, not a general requirement:

- It reads `MEMORY_PORT` (default `1234`) and `MEMORY_UPSTREAM` (default
  `http://127.0.0.1:8181`) from the environment or the config file. It only
  accepts a loopback upstream written as `http://127.0.0.1:<port>` (trailing
  slashes are trimmed); for any other upstream, start the server with
  `run_gateway.sh` directly.
- It reuses an already healthy model server on that loopback port; otherwise
  it launches the model with `QWEN4_SCRIPT` (default
  `/home/devin/Desktop/start_qwen4.sh`) and `QWEN4_PORT`/`QWEN4_BIND=127.0.0.1`.
  The model launcher itself is untouched by this repository.
- On first start, when authentication is enabled and no token is configured, it
  generates a 64-character hex token from `/dev/urandom`, writes it to the
  config file (mode 0600, directories mode 0700), and prints it once. No
  `openssl` or other runtime is needed. If `MEMORY_ALLOW_NO_AUTH=1`, it logs a
  warning and writes no token.
- It starts the gateway through `run_gateway.sh` in the background with
  `setsid nohup`, logging to
  `${XDG_STATE_HOME:-$HOME/.local/state}/memory-gateway/gateway.log`, and
  records PIDs in `/tmp/memory-gateway.pid` and `/tmp/llama-qwen4.pid`.
- Gateway readiness is polled for up to 180 seconds (900 x 0.2 s) so the first
  launch has time to compile the Rust release binary. On timeout or early exit
  it prints the log tail.
- `--stop` verifies the PID command line before signalling: it stops this
  stack's gateway (the Rust `memory-gateway` binary, a `run_gateway.sh`
  wrapper, or the gateway process from the previous release) and only the
  loopback `llama-server` whose host and port match this stack. Unrelated
  processes are left alone. `--status` only reads health and PID files.
- It refuses to start if the gateway port is occupied by a non-gateway service.

The original model script remains available for direct debugging; when the
memory gateway owns port 1234, that script refuses to start and prints the
stack-mode environment instead of stopping the running stack.

### Client setup

The gateway is client-agnostic. Point any OpenAI-compatible client at the
gateway's existing base URL (`http://<gateway-host>:1234/v1`) and set its API
key to the gateway token. No client change is required beyond the key.

All routes except `GET`/`HEAD` on `/health` and `/memory/healthz` require
`Authorization: Bearer <token>`. This includes `/props`, `/v1/models`, and
`/api/v0/models`, so clients must send the token on their probe requests too.
The gateway strips the incoming `Authorization` header before forwarding
upstream.

If the client cannot send an API key, set `MEMORY_ALLOW_NO_AUTH=1` only on a
trusted network. This is not recommended.

## Configuration

The gateway reads process environment variables first, then the env file at
`MEMORY_CONFIG` (default `~/.config/memory-gateway/gateway.env`), then built-in
defaults.

- `MEMORY_CONFIG` itself is read only from the process environment, trimmed and
  with `~` expanded. An empty value falls back to the default path. The launcher
  scripts compute the default as
  `${XDG_CONFIG_HOME:-$HOME/.config}/memory-gateway/gateway.env` and pass it via
  `MEMORY_CONFIG`; when the binary is run directly with `MEMORY_CONFIG` unset,
  its default is `~/.config/memory-gateway/gateway.env`.
- Precedence is process environment (non-empty) > env file (non-empty) >
  default. An empty environment value falls through to the file. Empty file
  values fall through to the default.
- The env file is plain `KEY=value`, one per line. `export KEY=value`, blank
  lines, and `#` comments are accepted; surrounding matched single or double
  quotes are stripped; later assignments win; lines without `=` are ignored. A
  missing or unreadable file is treated as empty. Keep the file mode 0600.
- Booleans accept `1`, `true`, `yes`, `on` and `0`, `false`, `no`, `off`
  (case-insensitive, surrounding whitespace ignored); anything else uses the
  default. Integers accept surrounding whitespace, an optional sign, and digit
  underscores; invalid values use the default. Values below a setting's
  minimum are clamped to that minimum. Timeouts are read as integer
  milliseconds and clamped after conversion to seconds.
- `MEMORY_DB` and `MEMORY_CONFIG` expand a leading `~`. `MEMORY_UPSTREAM` has
  trailing `/` characters stripped. `MEMORY_PORT` is not clamped; it must fit
  an unsigned 16-bit port (0-65535) or startup fails with an error.

### Settings

| Variable | Default | Purpose |
| --- | --- | --- |
| `MEMORY_CONFIG` | `~/.config/memory-gateway/gateway.env` | Env file path (read from the process environment only; launchers honor `XDG_CONFIG_HOME`). |
| `MEMORY_BIND` | `0.0.0.0` | Listen address for LAN clients. |
| `MEMORY_PORT` | `1234` | Gateway port, the port clients already use. |
| `MEMORY_UPSTREAM` | `http://127.0.0.1:8181` | Model server base URL (trailing slashes stripped); the default and the host adapter expect loopback. |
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
| `MEMORY_EXTRACT_MODEL` | empty | Model used for the hidden extraction pass; empty uses the request's `model`. |
| `MEMORY_EXTRACT_MAX_TOKENS` | `512` | Extraction output limit (minimum 32). |
| `MEMORY_EXTRACT_CONTEXT_MESSAGES` | `4` | Visible user/assistant messages sent to the extractor (minimum 1). |
| `MEMORY_EXTRACT_CONTEXT_CHARS` | `6000` | Character budget for extraction conversation context (minimum 200). |
| `MEMORY_EXTRACT_EXISTING_FACTS` | `30` | Existing keyed facts included so keys can be reused (minimum 1). |
| `MEMORY_EXTRACT_EXISTING_CHARS` | `220` | Per-existing-fact character cap in the extraction prompt (minimum 60). |
| `MEMORY_EXTRACT_MAX_ITEMS` | `6` | Maximum remembered items applied from one extraction (minimum 1). |
| `MEMORY_EXTRACT_FACT_CHARS` | `500` | Per-fact character cap (minimum 40). |
| `MEMORY_EXTRACT_TIMEOUT_MS` | `120000` | Extraction upstream total timeout in milliseconds (minimum 1000). |
| `MEMORY_EXTRACT_WAIT_MS` | `20000` | Maximum wait for pending archive/extraction before a new chat retrieves facts (minimum 0). |
| `MEMORY_PROBE_TIMEOUT_MS` | `5000` | Health/props/tokenize probe timeout in milliseconds (minimum 1000). |
| `MEMORY_CONNECT_TIMEOUT_MS` | `10000` | Upstream connect timeout in milliseconds (minimum 1000). |

`MEMORY_GATEWAY_TOKEN` is required unless `MEMORY_ALLOW_NO_AUTH=1` is set.
`deploy/qwen4/start_stack.sh` creates a token on first run when no token is
found in the environment or config file. The gateway logs a warning if
authentication is disabled.

`MEMORY_INJECT_EXCHANGES=1` is only a fallback for users who prefer transcript
recall; the default is curated facts only. `MEMORY_AUTO_EXTRACT=0` disables
model-driven extraction and leaves explicit facts and optional raw recall.

## HTTP surface

Validation, authentication, not-found, and upstream errors from the gateway's
own handlers use JSON of the form:

```json
{"error": {"message": "...", "type": "gateway_error"}}
```

The types are `gateway_error` (validation/admin), `authentication_error`
(401), and `upstream_error` (502). Unauthorized responses also carry
`WWW-Authenticate: Bearer`. Unexpected internal failures return a plain 500
`Internal Server Error`, and `TRACE`/`CONNECT` return a plain 405. Health `GET`
routes also accept `HEAD`, returning the same headers without a body.

### Health (unauthenticated)

| Method | Path | Behavior |
| --- | --- | --- |
| `GET` | `/health` | Proxies the upstream `/health` response: upstream status, body, and content-type are passed through. If the upstream is unreachable, returns 503 with `{"status":"error","error":"upstream unreachable"}`. |
| `GET` | `/memory/healthz` | Returns JSON with `gateway` (`ok`), `db` (`ok` or `error`), and `upstream` (`ok` or `down`). Status is 200 only when both the database and upstream are healthy; otherwise 503. |

### Chat completions (authenticated)

`POST /v1/chat/completions` gets memory injection and archive handling. The
request body is eligible only when:

- the `Content-Length` is known and at most `MEMORY_MAX_BODY_BYTES`;
- the body parses as a JSON object with a `messages` list;
- there is a `user` message and the latest user message has non-empty text.

An ineligible request is proxied byte-for-byte without memory injection or
archiving. This includes unknown-length bodies (for example chunked requests),
bodies over the cap, invalid JSON, non-object JSON, and chat payloads with no
usable user text. A body whose declared length is within the cap but whose
actual streamed bytes exceed it returns 413 `request body too large`. Bodies
whose declared length exceeds `MEMORY_LARGE_BODY_BYTES` acquire a single
shared parse permit, so at most one large body is parsed at a time.

For an eligible request the gateway:

1. waits (bounded by `MEMORY_EXTRACT_WAIT_MS`) for in-flight archive
   finalization and pending extraction jobs;
2. inserts the hidden silent-memory policy when `MEMORY_SILENT=1` and retrieves
   candidates from facts (plus exchanges when `MEMORY_INJECT_EXCHANGES=1`);
3. renders the memory block within `MEMORY_CHAR_BUDGET` and checks it with the
   context guard (see "How recall works");
4. injects the block before the latest user message and re-serializes the JSON
   body when the policy or a block is present;
5. forwards the request upstream with filtered headers: hop-by-hop headers,
   `Host`, `Authorization`, and `Accept-Encoding` are stripped, the gateway
   sends `Accept-Encoding: identity`, and `Content-Length` is recomputed.

The upstream response is relayed with its status preserved. Hop-by-hop headers
and upstream `Content-Length`/`Content-Encoding` are stripped; buffered
non-streaming chat responses get a freshly computed `Content-Length`. Buffered
reads (non-streaming chat, `/health`, `/props`, `/tokenize`, and extraction)
decode gzip/deflate bodies the way httpx does; raw streaming relay paths keep
the upstream bytes untouched.

- **Streaming (`text/event-stream`)**: bytes are relayed to the client
  unchanged while the gateway parses the SSE stream and captures
  `choices[0].delta.content`. The exchange is archived after the stream ends
  successfully for a 2xx upstream status.
- **Non-streaming JSON**: the response body is read fully and returned with the
  upstream status. A 2xx `application/json` response is archived when
  `choices[0].message.content` passes the same visibility checks.
- **Archiving**: only the visible final answer is captured. Reasoning fields,
  tool-call deltas, tool results, and usage-only chunks are ignored. Responses
  with tool calls, empty/whitespace-only content, a `finish_reason` other than
  `stop` (including `length` and `tool_calls`), content longer than
  `MEMORY_MAX_ARCHIVE_CHARS`, or responses that are cancelled or errored before
  completion are not archived. Only 2xx responses are archived. A tool loop's
  intermediates therefore create no rows; the final answer is paired once with
  the original latest user message.
- **Headers on chat requests**: an optional `X-Memory-Conversation` header is
  trimmed, clipped to 256 characters, and stored on the archived exchange. It
  is metadata only and is not used for retrieval routing.
- **Upstream errors**: a connection/send failure or a non-stream body read
  failure returns 502 with `type: "upstream_error"`. Archiving and extraction
  failures are logged and never fail the client response.

### Admin API (authenticated)

| Method | Path | Behavior |
| --- | --- | --- |
| `GET` | `/memory/facts?limit=100&offset=0` | Lists facts ordered pinned first, then `updated_at` descending and `id` descending. `limit` is clamped to 1-1000, `offset` to 0-1,000,000. Returns `{"facts": [...]}`. |
| `POST` | `/memory/facts` | Creates or updates a fact. JSON: `{"content": "...", "key": null, "pinned": null, "source": null}` with only `content` required. Empty/whitespace content is 400. A keyed upsert replaces content and preserves existing `pinned`/`source` unless supplied. Returns `{"fact": {...}}`. |
| `DELETE` | `/memory/facts/{id}` | Deletes a fact. Returns `{"deleted": true, "id": <id>}` or 404 `fact not found`. |
| `GET` | `/memory/exchanges?limit=100&offset=0` | Lists archived exchanges ordered `created_at` descending and `id` descending. `limit` 1-1000, `offset` 0-1,000,000. Returns `{"exchanges": [...]}`. |
| `DELETE` | `/memory/exchanges/{id}` | Deletes an exchange. Returns `{"deleted": true, "id": <id>}` or 404 `exchange not found`. |
| `GET` | `/memory/search?q=...&limit=8` | FTS search over facts and exchanges with the same tokenization as recall. `limit` is clamped to 1-100 and applies to each list. Returns `{"facts": [...], "exchanges": [...]}` with `rank` (BM25) on results; an empty query returns empty lists. |
| `GET` | `/memory/stats` | Returns `{"facts": n, "pinned_facts": n, "exchanges": n, "db_bytes": n, "schema_version": 2}`. `db_bytes` is the main database file size. |
| `GET` | `/memory/export` | Returns `{"version": 1, "exported_at": <unix seconds>, "facts": [...], "exchanges": [...]}` ordered by `id` ascending. `version` is the export payload format, not the SQLite schema version. |
| `POST` | `/memory/import` | Imports an export payload. Returns `{"facts": imported_facts, "exchanges": imported_exchanges}`. Invalid JSON or invalid items return 400. |

Import details: items are applied one at a time without a wrapping transaction;
on an error, items already imported stay imported. Facts are upserted by key
(if present) and counted per item; their `pinned` flag comes from the payload
(default false), and `created_at`/`updated_at` are restored when provided.
Exchanges are inserted with their `created_at` and `conversation_hint`; only
newly inserted exchanges are counted, so re-importing the same pair is
idempotent. `version` and `exported_at` are ignored.

### Transparent proxy

Every other method/path is a transparent streaming proxy to the model server,
including `/v1/completions`, `/v1/responses`, `/props`, `/v1/props`,
`/v1/models`, `/api/v0/models`, `/slots`, `/tokenize`, `/apply-template`,
`/metrics`, and unknown paths. Upstream statuses (including 404) and bodies are
passed through unchanged. Request bodies are streamed through; request
hop-by-hop headers, `Host`, `Authorization`, and `Accept-Encoding` are
stripped, and `Accept-Encoding: identity` is sent. Response hop-by-hop headers
and `Content-Length`/`Content-Encoding` are stripped. Only `POST
/v1/chat/completions` is intercepted for memory; other methods on that path
are proxied. Non-GET requests to `/health` and `/memory/healthz`, and admin
methods not handled by a route, also fall through to this proxy after
authentication.

The upstream client ignores proxy environment variables, does not follow
redirects, applies `MEMORY_CONNECT_TIMEOUT_MS` to connects and
`MEMORY_PROBE_TIMEOUT_MS` to health/props/tokenize probes, and applies no total
read timeout to streaming chat or proxied responses. Extraction requests use
`MEMORY_EXTRACT_TIMEOUT_MS`.

## Admin CLI

`memctl` is built as `target/release/memctl`. It reads the same configuration
(precedence and env file) as the gateway and talks to the gateway over
authenticated HTTP. The admin base URL is `MEMORY_ADMIN_URL` from the process
environment when set (trimmed, trailing slashes removed); otherwise it is
`http://<bind>:<port>` with a
wildcard bind (`0.0.0.0`, `::`, or empty) mapped to `127.0.0.1`. It sends the
bearer token unless `MEMORY_ALLOW_NO_AUTH=1`, ignores proxy environment
variables, uses a 30-second timeout, and never follows redirects.

```bash
cd /mnt/blue/memory-gateway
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
  with a trailing newline and sets the file mode to 0600, printing
  `wrote <path>`. `import` reads a JSON file with a leading `~` expanded.
- Server errors are printed to stderr as `HTTP <status>: <detail>` (or
  `request failed: ...` for connection errors), and the command exits 1.
- Commands exit 1 on error responses (for example 404 on a missing item),
  invalid or unreadable files, or request failures.

Explicit facts added here are injected on the next relevant turn. A client can
also call `POST /memory/facts` with the bearer token to write a fact.
Model-extracted facts appear in `list-facts` with `"source": "auto"`; pin,
correct, or delete them here like any other fact.

## Migration and production backup

### Schema versions

The database schema version is 2 (`PRAGMA user_version = 2`), reported as
`schema_version` by `/memory/stats`.

- A fresh database is created with the v2 schema and `user_version=2`.
- Opening a v1 database migrates it in place: the old fact triggers and fact
  FTS table are dropped, the v2 schema is applied (fact FTS uses
  `porter unicode61` so queries such as "what do I like" match "likes"), the
  fact FTS index is rebuilt from the preserved `facts` rows, and
  `user_version` is set to 2. Facts and exchanges are preserved; the exchange
  FTS table and its triggers are left intact.
- Opening a v2 database is idempotent.
- A database whose `user_version` is newer than 2 is refused with
  `memory database schema version <version> is newer than supported 2`; the
  gateway fails to start rather than modify it.
- The migration is one-way at the schema level, but the previous commit
  (`e62045a`) already uses schema version 2 and the same data paths, so it can
  open a migrated database without a data conversion (see "Rollback" below).

### Production backup before cutover

Build and test the Rust binaries first (that does not touch production data).
Then stop the stack, back up the database and config, and start the new
binary:

```bash
cd /mnt/blue/memory-gateway
CARGO_BUILD_JOBS=4 cargo build --release --locked
cargo test

bash deploy/qwen4/start_stack.sh --stop

STAMP="$(date +%Y%m%d-%H%M%S)"
BACKUP="$HOME/memory-gateway-backups/$STAMP"
mkdir -p "$BACKUP"
chmod 700 "$BACKUP" "$HOME/memory-gateway-backups"
cp -a "$HOME/.local/share/memory-gateway/memory.sqlite3"* "$BACKUP"/
cp -a "$HOME/.config/memory-gateway/gateway.env" "$BACKUP"/
chmod 600 "$BACKUP"/*
```

With the process stopped, copying the database plus any `-wal`/`-shm` files
together is consistent. If the `sqlite3` CLI is installed you can instead use
`sqlite3 ~/.local/share/memory-gateway/memory.sqlite3 ".backup '$BACKUP/memory.sqlite3'"`.
Skip the database copy on a fresh install with no database yet. Backups contain
the token and memory data; treat them as sensitive. The restore commands below
use the same `$BACKUP` value in the same shell.

Start the Rust stack and verify it:

```bash
bash deploy/qwen4/start_stack.sh
target/release/memctl stats          # expect schema_version 2
target/release/memctl list-facts
curl -sS http://127.0.0.1:1234/memory/healthz
```

If the cutover fails, stop the stack, restore the backup (or roll back to the
previous commit as described next), and restart. To restore the exact
pre-cutover database and config:

```bash
bash deploy/qwen4/start_stack.sh --stop
rm -f "$HOME/.local/share/memory-gateway/memory.sqlite3" \
      "$HOME/.local/share/memory-gateway/memory.sqlite3-wal" \
      "$HOME/.local/share/memory-gateway/memory.sqlite3-shm"
cp -a "$BACKUP"/memory.sqlite3* "$HOME/.local/share/memory-gateway/"
cp -a "$BACKUP/gateway.env" "$HOME/.config/memory-gateway/gateway.env"
```

Then start either the Rust stack or the previous commit. Restoring the backup
discards any facts or exchanges written after the backup was taken.

## Rollback to the previous Python commit

The previous implementation is commit `e62045a` ("Initial standalone memory
gateway"). It lives in this repository's Git history; the Rust cutover removes
the Python tree from the working tree, so rolling back restores it from Git.
This is the only section that uses the old Python/uv environment.

```bash
cd /mnt/blue/memory-gateway
bash deploy/qwen4/start_stack.sh --stop

# Keep any local work first if the working tree is dirty.
git status --short
git switch -c python-rollback e62045a
# or, without creating a branch: git checkout e62045a

# Recreate the virtual environment from the restored uv.lock.
uv sync --project /mnt/blue/memory-gateway

# Start the previous stack (model + Python gateway).
bash deploy/qwen4/start_stack.sh
```

Rollback notes:

- **Same schema and data directory.** Commit `e62045a` uses the same schema
  version 2, the same database path
  (`~/.local/share/memory-gateway/memory.sqlite3`), the same config file
  (`~/.config/memory-gateway/gateway.env`), and the same token. No data
  migration or conversion is required in either direction; facts and exchanges
  written by the Rust build are readable by the previous commit. If the
  pre-cutover database was v1 and the Rust build migrated it to v2, the
  previous commit opens it as v2 (and would also perform the same v1 -> v2
  migration if restored from a v1 backup).
- Stop the Rust stack first so the database is closed cleanly. The current
  `--stop` recognizes the previous release's gateway process as well as the
  Rust binary, so it can stop a running gateway before the checkout; the
  restored `start_stack.sh` from `e62045a` only recognizes its own process.
- `git switch`/`git checkout` replaces `run_gateway.sh`,
  `deploy/qwen4/start_stack.sh`, and the Rust sources with the Python
  versions; `uv sync` rebuilds `.venv` from the restored `pyproject.toml` and
  `uv.lock`. The token, config, database, and model launcher are not touched by
  the checkout.
- The extraction queue is in memory. Jobs that are still pending or in flight
  when the Rust gateway stops may be lost; their raw exchanges are already
  archived and remain available for audit or export.
- If you want the exact pre-cutover data state instead of the current
  database, restore the backup as shown in "Production backup before cutover"
  before starting the previous stack.
- Moving back to Rust later means checking out the Rust commit again and
  repeating the build, backup, and start steps; schema migration is automatic
  and does not need a separate tool.

## Purging memory

To remove everything in the curated memory bank and the raw audit archive:

```bash
cd /mnt/blue/memory-gateway
bash deploy/qwen4/start_stack.sh --stop
rm -f ~/.local/share/memory-gateway/memory.sqlite3 \
      ~/.local/share/memory-gateway/memory.sqlite3-wal \
      ~/.local/share/memory-gateway/memory.sqlite3-shm
bash deploy/qwen4/start_stack.sh
target/release/memctl stats
```

On the next start the database is recreated empty with schema version 2. This
leaves the token/config and each client's own chat history and API-key settings
untouched. Back up the database first if you might need it later; purging is
irreversible.

To remove only selected facts or raw audit rows, use
`target/release/memctl delete-fact` / `target/release/memctl delete-exchange`
or the admin API. Saying "forget ..." in chat deletes the curated fact through
extraction; the raw audit exchange remains until deleted or the database is
purged.

## Security and data

- Memory is local. The database directory is created mode 0700 and the
  database file is set mode 0600. The stack adapter writes the config file mode
  0600 and its directories mode 0700. Both `run_gateway.sh` and the server
  binary set umask 077.
- Bearer auth is used on all non-health routes and compared in constant time.
  There is no TLS on the gateway listener in this version; run it only on a
  trusted LAN, or put a TLS reverse proxy in front of it.
- Incoming `Authorization` is stripped before forwarding upstream, so the
  gateway token is never sent to the model server.
- The upstream client ignores proxy environment variables and does not follow
  redirects. The default upstream is loopback HTTP.
- Normal logs go to stderr and are controlled by `RUST_LOG` (default
  `info,reqwest=warn,hyper=warn,hyper_util=warn,rustls=warn`). Request logs
  contain method, path, status, and latency in milliseconds; extraction logs
  contain counts and error types; error logs contain error types. Message
  content, reasoning content, and fact text are not logged.
- There is no content moderation or filtering anywhere in the memory path.
  This is intentional and required for the abliterated-content use case.
- There is no at-rest encryption in this version. Database export files
  created by `memctl export` are chmodded to 0600; treat backups and exports as
  sensitive.
- Use `DELETE /memory/exchanges/{id}` or delete facts to remove individual
  items. The admin API/CLI and natural-language "forget" are the only deletion
  paths. Full purge instructions are above.
- Auto-extracted facts are model output. Review them with
  `target/release/memctl list-facts`; they can be wrong, stale, or missed. The
  raw exchange remains for audit.
- `MEMORY_ALLOW_NO_AUTH=1` disables authentication for every non-health route,
  including the admin API. Use it only on a trusted local network and expect a
  warning at startup.

## Limitations and known tradeoffs

- Only `POST /v1/chat/completions` is intercepted. Raw completions, Responses
  API, embeddings, and other endpoints pass through without memory.
- Bodies with unknown length (for example chunked requests) or over
  `MEMORY_MAX_BODY_BYTES` pass through without injection or archive. A known
  content-length under the cap is processed. Current clients send a
  content-length for their chat and media requests.
- Media token counts are not known precisely by the gateway. The context guard
  uses text and tool-schema estimates plus `/tokenize` on the memory block; a
  media-heavy prompt extremely close to the context limit can be
  under-counted. This is a known edge case.
- A prompt with memory injected can re-prefill the latest exchange, including
  preserved reasoning. This is the cost of not invalidating the entire
  conversation prefix. Measure latency with the real model before raising the
  budget or top-k defaults.
- Automatic extraction adds one small hidden inference after each completed
  reply. With the single upstream slot, a new chat may wait up to
  `MEMORY_EXTRACT_WAIT_MS` for pending extraction before recalling facts.
  Extraction is thinking-off and bounded by `MEMORY_EXTRACT_MAX_TOKENS` /
  `MEMORY_EXTRACT_CONTEXT_CHARS`; adjust those if extraction is too slow.
- The extraction queue is in memory only. A hard stop or shutdown timeout can
  drop queued jobs; raw exchanges are archived before extraction is queued and
  are not automatically re-extracted later.
- Only curated facts are recalled by default. Raw exchanges remain in the
  audit table but are not injected unless `MEMORY_INJECT_EXCHANGES=1`. A
  natural-language "forget" removes facts, not raw audit rows.
- Fact FTS uses the English Porter stemmer. Non-English facts are matched more
  literally; recent auto facts are still considered before the budget cut.
- The silent-memory behavior is a hidden prompt instruction, not a post-hoc
  output filter. It prevents memory disclaimers and saving announcements in
  tested flows; the model may still use an ordinary acknowledgement such as
  "Got it." The extraction output itself is never shown. Preserved
  `reasoning_content` can still mention the memory instructions when a client
  chooses to expose thought process.
- Single-user shared bank only. Per-user or per-project banks are deferred.
  `X-Memory-Conversation` is optional metadata (trimmed, max 256 characters),
  not a routing key.
- Client-side memory UI, per-client memory tools, and client export/import
  integrations are separate work and not required for this version.
- No external memory service, cloud APIs, second model server, or embedding
  search is used in this version.
- `deploy/qwen4/start_stack.sh` only manages a loopback upstream written as
  `http://127.0.0.1:<port>`; use `run_gateway.sh` with a hand-started upstream
  for other addresses.
