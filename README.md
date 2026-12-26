# Memory gateway

A small server-side memory layer for an OpenAI-compatible llama-server.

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

There is no second model, no new weights, no Hindsight, and no content filter
or moderation in the memory path. See "Model and abliteration policy" below.

## Layout

```text
memory-gateway/
  pyproject.toml            # dependencies and memctl/memory-gateway entry points
  uv.lock
  README.md
  run_gateway.sh            # foreground launcher for the gateway only
  deploy/qwen4/
    start_stack.sh          # optional host adapter: Qwen4 model + gateway
  src/memory_gateway/
    config.py               # environment / env-file configuration
    store.py                # SQLite schema, facts, exchanges, FTS5
    retrieval.py            # tokenizing, candidate selection, prompt rendering
    extractor.py            # hidden model-driven fact extraction worker
    sse.py                  # incremental SSE parser and answer capture
    upstream.py             # llama-server probes and HTTP client
    app.py                  # Starlette app, auth, proxy, memory injection
    cli.py                  # memctl
  tests/                    # unit tests and mock-upstream integration tests
```

The gateway itself is client- and server-agnostic apart from its OpenAI and
llama-server probes. `deploy/qwen4/start_stack.sh` is an optional, host-specific
adapter for one Qwen4 installation; other deployments can start the upstream
themselves and use `run_gateway.sh`.

## How recall works

- The query is the latest user message's text parts. Media parts are archived
  as `[image]`, `[video]`, or `[audio]` placeholders and are never stored as
  base64.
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
  items are clipped deterministically. No block is added when no candidate
  fits or the context guard rejects it.
- The prompt has a context guard: it reads `/props`, estimates prompt tokens
  conservatively, counts the memory block with `/tokenize` when available, and
  trims or skips memory near the context limit.
- Two internal messages are added: a stable `<memory_policy>` instruction at
  the start of the system messages (after any leading system messages) that
  tells the assistant to stay silent about memory, and the
  `<long_term_memory>` block before the last user message. Neither is visible
  to clients or archived.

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
  6000 characters by default) and existing keyed facts (30 by default) so it
  can update a fact by reusing its key instead of duplicating it.
- The model returns a small JSON object:
  `{"remember":[{"key":"...","content":"..."}],"forget":["key"]}`.
  Explicit user requests such as "remember this" or "forget my locker code"
  are honored. Ordinary small talk is not saved. Explicitly removing a fact
  requires an existing key; updates use `remember` with the existing key.
- Remember and forget can appear for the same key when the model treats a
  correction as replacing an old fact. Remember wins for that key, so a
  correction updates the fact instead of deleting it.
- Saved facts use `source=auto`. If a new fact has no usable key, the gateway
  derives an `auto_<hash>` key so it can still be managed. New facts are
  unpinned; a manual pin still works through the admin API.
- A new chat waits up to `MEMORY_EXTRACT_WAIT_MS` (20 seconds by default) for
  pending extraction jobs before retrieving facts. This keeps an immediately
  following question from missing the fact just learned.
- Extraction failures are logged and skipped. They never fail the user's chat
  response. The raw exchange remains in the audit table.

The user can steer memory naturally by saying "remember ..." or "forget ...",
or explicitly with the admin API/CLI. The model decides what durable
information is worth keeping in other turns.

## What is stored

- `facts`: curated memories from explicit user/admin writes and the hidden
  extractor. Fields: optional unique key, content, pinned flag, source
  (`auto` for extracted facts), and timestamps. A keyed upsert replaces content
  and preserves the pinned state unless explicitly changed.
- `exchanges`: raw completed user/assistant pairs kept for audit and extraction
  context. Fields: created time, optional `X-Memory-Conversation` hint, and a
  unique hash of the exact pair. They are not recalled by default.
- FTS5 external-content tables for both, maintained by SQLite triggers.
- Automatic extraction and explicit facts are derived data; raw exchanges stay
  the source of truth for re-processing and audit. A natural-language "forget"
  deletes the curated fact, not the raw audit row.

Only visible final answers are stored. Reasoning fields (`reasoning_content`,
`reasoning`, `thinking`, `reasoning_details`), tool-call deltas, tool results,
and media payloads are never stored. Responses that use tools, are empty,
are cancelled or errored, or have `finish_reason == "length"` are not
archived. Tool-loop intermediates therefore produce no row; the final answer
is paired with the original latest user message once.

## Model and abliteration policy

- Automatic extraction is a generative memory path, so it runs on the existing
  abliterated model with thinking disabled. There is no new model download, no
  second server, no extra weights, and no Hindsight; the gateway only adds a
  small hidden inference after a completed reply.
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

- Linux with Python 3.12 or newer (developed on Python 3.15).
- `uv` for the first environment sync, or an existing `.venv`.
- SQLite compiled with FTS5 (the host Python has it).
- A model server that supports OpenAI chat completions and accepts a `system`
  message before the latest user message. The gateway reads the context size
  from `/props` and counts tokens with `/tokenize` when those probes exist.
- The extraction pass sends `chat_template_kwargs` to disable thinking, as the
  current Qwen4 stack supports. If a future server rejects that request,
  extraction fails safely and the chat response is unaffected.

## Configuration

The gateway reads process environment variables first, then
`$MEMORY_CONFIG` or `~/.config/memory-gateway/gateway.env`. The env file is a
plain `KEY=value` file with `export` and `#` comments allowed. The config file
should be mode 0600.

Defaults:

| Variable | Default | Purpose |
| --- | --- | --- |
| `MEMORY_BIND` | `0.0.0.0` | Listen address for LAN clients |
| `MEMORY_PORT` | `1234` | Gateway port, the port clients already use |
| `MEMORY_UPSTREAM` | `http://127.0.0.1:8181` | Loopback model server |
| `MEMORY_GATEWAY_TOKEN` | none | Bearer token for all non-health routes |
| `MEMORY_ALLOW_NO_AUTH` | `0` | Set to `1` only for trusted local testing |
| `MEMORY_DB` | `~/.local/share/memory-gateway/memory.sqlite3` | SQLite database |
| `MEMORY_CHAR_BUDGET` | `3000` | Total memory message character cap |
| `MEMORY_TOP_FACTS` | `8` | Query-relevant facts (pinned and recent auto facts are additional) |
| `MEMORY_TOP_EXCHANGES` | `8` | Query-relevant exchanges when raw fallback is enabled |
| `MEMORY_RECENT_AUTO_FACTS` | `12` | Recent `source=auto` facts always considered before the budget cut |
| `MEMORY_AUTO_EXTRACT` | `1` | Run the hidden model extraction pass after completed answers |
| `MEMORY_INJECT_EXCHANGES` | `0` | `0` keeps raw exchanges audit-only; `1` restores transcript fallback |
| `MEMORY_SILENT` | `1` | Inject the hidden instruction not to discuss memory or saving |
| `MEMORY_EXTRACT_MODEL` | request model | Model used for the hidden extraction pass |
| `MEMORY_EXTRACT_MAX_TOKENS` | `512` | Extraction output limit |
| `MEMORY_EXTRACT_CONTEXT_MESSAGES` | `4` | Visible user/assistant messages sent to the extractor |
| `MEMORY_EXTRACT_CONTEXT_CHARS` | `6000` | Character budget for extraction conversation context |
| `MEMORY_EXTRACT_EXISTING_FACTS` | `30` | Existing keyed facts included so keys can be reused |
| `MEMORY_EXTRACT_EXISTING_CHARS` | `220` | Per-existing-fact character cap in the extraction prompt |
| `MEMORY_EXTRACT_MAX_ITEMS` | `6` | Maximum remembered items applied from one extraction |
| `MEMORY_EXTRACT_FACT_CHARS` | `500` | Per-fact character cap |
| `MEMORY_EXTRACT_TIMEOUT_MS` | `120000` | Extraction upstream timeout |
| `MEMORY_EXTRACT_WAIT_MS` | `20000` | Max wait for pending extraction before a new chat retrieves facts |
| `MEMORY_MAX_BODY_BYTES` | `268435456` (256 MiB) | Body size eligible for memory injection |
| `MEMORY_LARGE_BODY_BYTES` | `8388608` (8 MiB) | Bodies above this share a single large-parse gate |
| `MEMORY_RESERVE_TOKENS` | `1024` | Completion reserve when request has no positive `max_tokens` |
| `MEMORY_N_CTX_FALLBACK` | `32768` | Used only if `/props` does not provide a context size |
| `MEMORY_PROPS_REFRESH_SECONDS` | `60` | `/props` context-size cache lifetime |
| `MEMORY_MAX_ARCHIVE_CHARS` | `200000` | Answers longer than this are not archived |
| `MEMORY_PROBE_TIMEOUT_MS` | `5000` | Health/props/tokenize probe timeout |
| `MEMORY_CONNECT_TIMEOUT_MS` | `10000` | Upstream connect timeout |

`MEMORY_GATEWAY_TOKEN` is required unless `MEMORY_ALLOW_NO_AUTH=1` is set.
`deploy/qwen4/start_stack.sh` creates a token on first run when the config file is absent.
The gateway prints a warning if authentication is disabled.

`MEMORY_INJECT_EXCHANGES=1` is only a fallback for users who prefer transcript
recall; the default is curated facts only. `MEMORY_AUTO_EXTRACT=0` disables
model-driven extraction and leaves explicit facts and optional raw recall.

## Running

For the included Qwen4 host adapter, the normal launch starts the model server
on a loopback port and the gateway on 1234:

```bash
bash /mnt/blue/memory-gateway/deploy/qwen4/start_stack.sh
```

`deploy/qwen4/start_stack.sh --status` reports the model and gateway, and
`deploy/qwen4/start_stack.sh --stop` stops only processes started by this stack. The
launcher reuses an already healthy model server instead of reloading it.
The original model script remains available for direct debugging; when the
memory gateway owns port 1234, that script refuses to start and prints the
stack-mode environment instead of stopping the running stack.

For debugging, the gateway can be run alone in the foreground against an
already running model server:

```bash
cd /mnt/blue/memory-gateway
MEMORY_CONFIG=~/.config/memory-gateway/gateway.env ./run_gateway.sh
```

`run_gateway.sh` creates the `.venv` with `uv sync` if needed. The stack
adapter logs to `~/.local/state/memory-gateway/gateway.log` and uses
`/tmp/memory-gateway.pid`.

## Client setup

The gateway is client-agnostic. Point any OpenAI-compatible client, for example
Orbal, at the existing base URL (`http://192.168.1.126:1234/v1`) and set its
API key or Remote API Key to the gateway token. Orbal needs no code change.
Other OpenAI-compatible clients use the same base URL and bearer token.

All routes except `GET /health` and `GET /memory/healthz` require
`Authorization: Bearer <token>`. This includes `/props`, `/v1/models`, and
`/api/v0/models`, so clients must send the token on their probe requests too.
Clients must send the token on those probe requests too; Orbal already sends
its API key on them. The gateway strips the incoming Authorization header
before forwarding upstream.

If the client cannot send an API key, set `MEMORY_ALLOW_NO_AUTH=1` only on a
trusted network. This is not recommended.

## HTTP surface

- `POST /v1/chat/completions` - memory injection and archive.
- `GET /health` - upstream health, unauthenticated.
- `GET /memory/healthz` - gateway DB + upstream health, unauthenticated.
- `POST/GET /memory/facts`, `DELETE /memory/facts/{id}` - explicit facts.
- `GET /memory/exchanges`, `DELETE /memory/exchanges/{id}` - archived exchanges.
- `GET /memory/search?q=...` - FTS search over facts and exchanges.
- `GET /memory/stats` - counts and database size.
- `GET /memory/export`, `POST /memory/import` - JSON backup/restore.
- Every other method/path is a transparent streaming proxy to the model
  server, including `/v1/completions`, `/v1/responses`, `/props`, `/v1/props`,
  `/v1/models`, `/api/v0/models`, `/v1/models`, `/slots`, `/tokenize`,
  `/apply-template`, and metrics. Upstream 404s and other statuses are passed
  through unchanged. Only chat completions get memory.

## Admin CLI

`memctl` reads the same config file and talks to the gateway over authenticated
HTTP. It is installed in `.venv/bin/memctl`:

```bash
cd /mnt/blue/memory-gateway
.venv/bin/memctl add-fact "User prefers metric units." --key units --pinned
.venv/bin/memctl list-facts
.venv/bin/memctl search "favorite color"
.venv/bin/memctl list-exchanges --limit 20
.venv/bin/memctl delete-fact 2
.venv/bin/memctl delete-exchange 3
.venv/bin/memctl stats
.venv/bin/memctl export ~/memory-export.json
.venv/bin/memctl import ~/memory-export.json
```

Explicit facts added here are injected on the next relevant turn. A client can
also call `POST /memory/facts` with the bearer token to write a fact.
Model-extracted facts appear in `list-facts` with `"source": "auto"`; pin,
correct, or delete them here like any other fact.

## Purging memory

To remove everything in the curated memory bank and the raw audit archive:

```bash
cd /mnt/blue/memory-gateway
bash deploy/qwen4/start_stack.sh --stop
rm -f ~/.local/share/memory-gateway/memory.sqlite3 \
      ~/.local/share/memory-gateway/memory.sqlite3-wal \
      ~/.local/share/memory-gateway/memory.sqlite3-shm
bash deploy/qwen4/start_stack.sh
.venv/bin/memctl stats
```

This leaves the token/config and each client's own chat history and API-key
settings untouched. To remove only selected facts or raw audit rows, use
`memctl delete-fact` / `memctl delete-exchange`. Saying "forget ..." in chat
deletes the curated fact through extraction; the raw audit exchange remains
until deleted or the database is purged.

## Tests

```bash
cd /mnt/blue/memory-gateway
.venv/bin/python -m pytest -q
```

The suite covers FTS5 storage and Porter matching, automatic extraction,
remember/forget and update conflicts, silent policy injection, facts-only
default recall, budgets, dedupe, SSE parsing, mock-upstream chat streaming,
memory injection placement, reasoning/tool preservation, tool-loop archiving,
errors, auth, large-body and chunked pass-through, media placeholders, context
guards, and admin APIs. Process-level smoke tests cover the real Uvicorn
relay, CLI, client cancellation, and live cross-conversation recall; live
acceptance against a live model and client is performed after the stack is
running.

## Security and data

- Memory is local. The database directory is created mode 0700 and the
  database file is set mode 0600.
- Normal logs contain method, path, status, latency, hit counts, and error
  types, not message content.
- Bearer auth is used on all non-health routes. There is no TLS in this
  version; run it only on a trusted LAN, or put a TLS reverse proxy in front
  of it.
- There is no content moderation or filtering anywhere in the memory path.
  This is intentional and required for the abliterated-content use case.
- There is no at-rest encryption in this version. Database export files
  created by `memctl export` are chmodded to 0600; treat backups as sensitive.
- Use `DELETE /memory/exchanges/{id}` or delete facts to remove individual
  items. The admin API and CLI are the only deletion paths. Full purge
  instructions are above.
- Auto-extracted facts are model output. Review them with `memctl list-facts`;
  they can be wrong, stale, or missed. The raw exchange remains for audit.

## Limitations and known tradeoffs

- Only `POST /v1/chat/completions` is intercepted. Raw completions, Responses
  API, embeddings, and other endpoints pass through without memory.
- Bodies with unknown length (for example chunked requests) or over
  `MEMORY_MAX_BODY_BYTES` pass through without injection or archive. A known
  content-length under the cap is processed. Current clients send a
  content-length for their chat and media requests.
- Media token counts are not known precisely by the gateway. The context
  guard uses text and tool-schema estimates plus `/tokenize` on the memory
  block; a media-heavy prompt extremely close to the context limit can be
  under-counted. This is a known edge case.
- A prompt with memory injected can re-prefill the latest exchange, including
  preserved reasoning. This is the cost of not invalidating the entire
  conversation prefix. Measure latency with the real model before raising the
  budget or top-k defaults.
- Automatic extraction adds one small hidden inference after each completed
  reply. With the single upstream slot, a new chat may wait up to
  `MEMORY_EXTRACT_WAIT_MS` for pending extraction before recalling facts.
  Extraction is thinking-off and bounded by
  `MEMORY_EXTRACT_MAX_TOKENS`/`MEMORY_EXTRACT_CONTEXT_CHARS`; adjust those if
  extraction is too slow.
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
  `X-Memory-Conversation` is optional metadata, not a routing key.
- Client-side memory UI, per-client memory tools, and client export/import
  integrations are separate work and not required for this version.
- No Hindsight, Mem0, Letta, cloud APIs, second model server, or embedding
  search in this version.
