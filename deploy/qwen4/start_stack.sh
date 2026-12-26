#!/usr/bin/env bash
set -euo pipefail

# Optional Qwen4 host adapter: start the local model server on a loopback port,
# then run the Rust memory gateway on the LAN-facing port clients already use.

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
QWEN4_SCRIPT="${QWEN4_SCRIPT:-/home/devin/Desktop/start_qwen4.sh}"
LLAMA_PIDFILE="/tmp/llama-qwen4.pid"
GATEWAY_PIDFILE="/tmp/memory-gateway.pid"
CONFIG_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/memory-gateway"
CONFIG_FILE="${MEMORY_CONFIG:-$CONFIG_DIR/gateway.env}"
STATE_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/memory-gateway"
GATEWAY_LOG="$STATE_DIR/gateway.log"

log() { printf '[memory-stack] %s\n' "$*"; }

usage() {
  cat <<'EOF'
Usage: start_stack.sh [--status|--stop]

  (no args)  Start the model server on loopback and the memory gateway on 1234.
             The first launch builds the release binary (allow up to 180 seconds).
  --status   Show model and gateway health and PID file state.
  --stop     Stop only this stack's gateway and loopback model server.
EOF
}

http_code() {
  curl -sS -m 2 -o /dev/null -w '%{http_code}' "$1" 2>/dev/null || true
}

pid_alive() {
  local pid="${1:-}"
  [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null
}

pid_cmdline() {
  local pid="${1:-}"
  [[ -n "$pid" && -r "/proc/$pid/cmdline" ]] && tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true
}

# True only for this stack's gateway: the Rust binary (target/release/memory-gateway
# or an installed memory-gateway), the run_gateway.sh wrapper while the first build
# is still running, or the gateway process from the previous release for rollback.
is_gateway_process() {
  local pid="${1:-}" cmd exe first
  cmd="$(pid_cmdline "$pid")"
  [[ -n "$cmd" ]] || return 1
  [[ "$cmd" == *"$PROJECT_DIR/run_gateway.sh"* ]] && return 0
  read -r first _ <<<"$cmd" || true
  [[ "${first##*/}" == "memory-gateway" ]] && return 0
  [[ "$cmd" == *"-m memory_gateway"* ]] && return 0
  if [[ -r "/proc/$pid/exe" ]]; then
    exe="$(readlink -f "/proc/$pid/exe" 2>/dev/null || true)"
    exe="${exe% (deleted)}"
    [[ "${exe##*/}" == "memory-gateway" ]] && return 0
  fi
  return 1
}

env_value() {
  local key="$1" default="${2:-}" value=""
  if [[ -n "${!key:-}" ]]; then
    value="${!key}"
  elif [[ -f "$CONFIG_FILE" ]]; then
    value="$(sed -n "s/^[[:space:]]*\(export[[:space:]]\{1,\}\)\?${key}=//p" "$CONFIG_FILE" | tail -n 1)"
    case "$value" in
      \"*\") value="${value:1:${#value}-2}" ;;
      \'*\') value="${value:1:${#value}-2}" ;;
    esac
  fi
  [[ -n "$value" ]] || value="$default"
  printf '%s' "$value"
}

GATEWAY_PORT="$(env_value MEMORY_PORT 1234)"
UPSTREAM_URL="$(env_value MEMORY_UPSTREAM http://127.0.0.1:8181)"
while [[ "$UPSTREAM_URL" == */ ]]; do
  UPSTREAM_URL="${UPSTREAM_URL%/}"
done
MODEL_PORT=""

# Pure Bash parser: the stack launcher only manages a loopback upstream written
# as http://127.0.0.1:<port>. Any other upstream is rejected.
resolve_upstream() {
  local port
  MODEL_PORT=""
  if [[ "$UPSTREAM_URL" =~ ^http://127\.0\.0\.1:([0-9]{1,5})$ ]]; then
    port="$((10#${BASH_REMATCH[1]}))"
    if (( port >= 1 && port <= 65535 )); then
      MODEL_PORT="$port"
      return 0
    fi
  fi
  return 1
}

# Generate a 64-hex-character token from /dev/urandom; no openssl required.
random_token() {
  local token=""
  if command -v od >/dev/null 2>&1; then
    token="$(od -An -N32 -tx1 /dev/urandom 2>/dev/null | tr -d ' \n\r' || true)"
  fi
  if [[ ! "$token" =~ ^[0-9a-f]{64}$ ]] && command -v xxd >/dev/null 2>&1; then
    token="$(xxd -l 32 -p -c 32 /dev/urandom 2>/dev/null | tr -d ' \n\r' || true)"
  fi
  if [[ ! "$token" =~ ^[0-9a-f]{64}$ ]]; then
    return 1
  fi
  printf '%s' "$token"
}

ensure_config_and_token() {
  mkdir -p "$CONFIG_DIR" "$STATE_DIR"
  chmod 700 "$CONFIG_DIR" "$STATE_DIR" 2>/dev/null || true
  local allow token generated=0
  allow="$(env_value MEMORY_ALLOW_NO_AUTH 0)"
  token="$(env_value MEMORY_GATEWAY_TOKEN "")"
  if [[ "$allow" != "1" && -z "$token" ]]; then
    if ! token="$(random_token)"; then
      log "ERROR: could not generate a token from /dev/urandom (need od or xxd plus tr)."
      exit 1
    fi
    mkdir -p "$(dirname "$CONFIG_FILE")"
    if [[ -f "$CONFIG_FILE" ]]; then
      ( umask 077; printf '\nMEMORY_GATEWAY_TOKEN=%s\n' "$token" >> "$CONFIG_FILE" )
    else
      ( umask 077; printf '# Memory gateway\nMEMORY_GATEWAY_TOKEN=%s\n' "$token" > "$CONFIG_FILE" )
    fi
    chmod 600 "$CONFIG_FILE" 2>/dev/null || true
    generated=1
  fi
  if [[ "$generated" == "1" ]]; then
    log "Generated gateway token: $token"
    log "Set your client's API key to this token. It is saved in $CONFIG_FILE."
  elif [[ "$allow" == "1" ]]; then
    log "WARNING: gateway authentication is disabled by MEMORY_ALLOW_NO_AUTH=1."
  fi
}

stop_pid() {
  local pid="$1" label="$2" i
  pid_alive "$pid" || return 0
  log "Stopping $label (pid $pid)..."
  kill "$pid" 2>/dev/null || true
  for i in $(seq 1 40); do
    pid_alive "$pid" || return 0
    sleep 0.2
  done
  if pid_alive "$pid"; then
    log "Force killing $label (pid $pid)."
    kill -9 "$pid" 2>/dev/null || true
    sleep 0.2
  fi
}

stop_stack() {
  local pid
  if [[ -f "$GATEWAY_PIDFILE" ]]; then
    pid="$(cat "$GATEWAY_PIDFILE" 2>/dev/null || true)"
    if pid_alive "$pid"; then
      if is_gateway_process "$pid"; then
        stop_pid "$pid" "memory gateway"
        rm -f "$GATEWAY_PIDFILE"
      else
        log "Refusing to stop pid $pid: not the memory gateway."
      fi
    else
      rm -f "$GATEWAY_PIDFILE"
    fi
  fi

  if [[ -f "$LLAMA_PIDFILE" ]]; then
    pid="$(cat "$LLAMA_PIDFILE" 2>/dev/null || true)"
    if pid_alive "$pid"; then
      local cmd
      cmd="$(pid_cmdline "$pid")"
      if [[ -n "$MODEL_PORT" && "$cmd" == *"llama-server"* && "$cmd" == *"--host 127.0.0.1"* && "$cmd" == *"--port ${MODEL_PORT}"* ]]; then
        stop_pid "$pid" "loopback model server on port ${MODEL_PORT}"
        rm -f "$LLAMA_PIDFILE"
      else
        log "Leaving llama-server pid $pid alone: it is not this stack's loopback server."
      fi
    else
      rm -f "$LLAMA_PIDFILE"
    fi
  fi
}

status_stack() {
  local gateway_code model_code pid
  gateway_code="$(http_code "http://127.0.0.1:${GATEWAY_PORT}/memory/healthz")"
  log "Gateway port ${GATEWAY_PORT}: /memory/healthz HTTP ${gateway_code:-000}"
  log "Upstream: ${UPSTREAM_URL}"
  if resolve_upstream; then
    model_code="$(http_code "http://127.0.0.1:${MODEL_PORT}/health")"
    log "Model port ${MODEL_PORT}: /health HTTP ${model_code:-000}"
  else
    log "Stack launcher only manages a local upstream at http://127.0.0.1:<port>."
  fi
  if [[ -f "$GATEWAY_PIDFILE" ]]; then
    pid="$(cat "$GATEWAY_PIDFILE" 2>/dev/null || true)"
    pid_alive "$pid" && log "Gateway pid: $pid" || log "Gateway pid file is stale."
  fi
  if [[ -f "$LLAMA_PIDFILE" ]]; then
    pid="$(cat "$LLAMA_PIDFILE" 2>/dev/null || true)"
    pid_alive "$pid" && log "Model pid: $pid" || log "Model pid file is stale."
  fi
  log "Config: $CONFIG_FILE"
  log "Gateway log: $GATEWAY_LOG"
}

run_start() {
  resolve_upstream || {
    log "ERROR: stack launcher only supports MEMORY_UPSTREAM=http://127.0.0.1:<port> (got ${UPSTREAM_URL})."
    log "       Use run_gateway.sh with a hand-started upstream for other addresses."
    exit 1
  }

  local gateway_code health_code gateway_up=0 model_code
  gateway_code="$(http_code "http://127.0.0.1:${GATEWAY_PORT}/memory/healthz")"
  if [[ "$gateway_code" == "200" || "$gateway_code" == "503" ]]; then
    gateway_up=1
  elif [[ -n "$gateway_code" && "$gateway_code" != "000" ]]; then
    log "ERROR: port ${GATEWAY_PORT} is occupied by a non-gateway service (HTTP ${gateway_code} on /memory/healthz). Stop it first."
    exit 1
  else
    health_code="$(http_code "http://127.0.0.1:${GATEWAY_PORT}/health")"
    if [[ -n "$health_code" && "$health_code" != "000" ]]; then
      log "ERROR: port ${GATEWAY_PORT} is occupied by a service that is not the memory gateway (HTTP ${health_code} on /health)."
      log "       If a direct model is running there, stop it first: kill \$(cat ${LLAMA_PIDFILE})"
      exit 1
    fi
  fi

  if [[ "$gateway_up" != "1" ]]; then
    ensure_config_and_token
  fi

  model_code="$(http_code "http://127.0.0.1:${MODEL_PORT}/health")"
  if [[ "$model_code" == "200" ]]; then
    log "Model server already healthy on 127.0.0.1:${MODEL_PORT}; reusing it."
  else
    if [[ ! -f "$QWEN4_SCRIPT" ]]; then
      log "ERROR: model launcher not found: $QWEN4_SCRIPT"
      exit 1
    fi
    log "Starting model server on 127.0.0.1:${MODEL_PORT}..."
    if ! QWEN4_PORT="$MODEL_PORT" QWEN4_BIND="127.0.0.1" bash "$QWEN4_SCRIPT"; then
      log "ERROR: model launcher failed."
      exit 1
    fi
    if [[ "$(http_code "http://127.0.0.1:${MODEL_PORT}/health")" != "200" ]]; then
      log "ERROR: model server is not healthy after launch."
      exit 1
    fi
  fi

  if [[ "$gateway_up" != "1" ]]; then
    log "Starting memory gateway on 0.0.0.0:${GATEWAY_PORT} with upstream ${UPSTREAM_URL}..."
    mkdir -p "$STATE_DIR"
    (
      cd "$PROJECT_DIR"
      setsid nohup env MEMORY_CONFIG="$CONFIG_FILE" "$PROJECT_DIR/run_gateway.sh" >>"$GATEWAY_LOG" 2>&1 &
      echo $! >"$GATEWAY_PIDFILE"
    )
  fi

  local i code pid
  # First launch may need to compile the Rust release binary; allow 180 seconds.
  for i in $(seq 1 900); do
    code="$(http_code "http://127.0.0.1:${GATEWAY_PORT}/memory/healthz")"
    if [[ "$code" == "200" ]]; then
      log "Stack ready."
      log "Gateway: http://0.0.0.0:${GATEWAY_PORT}/v1"
      log "Upstream: ${UPSTREAM_URL}"
      log "Config: $CONFIG_FILE"
      log "Gateway log: $GATEWAY_LOG"
      return 0
    fi
    if [[ "$gateway_up" != "1" && -f "$GATEWAY_PIDFILE" ]]; then
      pid="$(cat "$GATEWAY_PIDFILE" 2>/dev/null || true)"
      if ! pid_alive "$pid"; then
        log "ERROR: gateway process exited during startup. Log tail:"
        tail -n 20 "$GATEWAY_LOG" 2>/dev/null || true
        return 1
      fi
    fi
    sleep 0.2
  done
  log "ERROR: gateway did not become healthy within 180 seconds (includes any first Rust release build). Log tail:"
  tail -n 20 "$GATEWAY_LOG" 2>/dev/null || true
  return 1
}

case "${1:-}" in
  "")
    run_start
    ;;
  --start)
    run_start
    ;;
  --stop)
    resolve_upstream || MODEL_PORT=""
    stop_stack
    ;;
  --status)
    status_stack
    ;;
  -h|--help)
    usage
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac
