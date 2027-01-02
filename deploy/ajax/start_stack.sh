#!/usr/bin/env bash
set -euo pipefail

# Optional Ajax host adapter: start the local llama.cpp Ajax server on loopback,
# then run the Rust SenSen server on the LAN-facing port clients already use.
# This profile and deploy/qwen4/start_stack.sh share SenSen's default port and
# config; stop the other profile before switching models.

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
AJAX_SCRIPT="${AJAX_SCRIPT:-$PROJECT_DIR/deploy/ajax/start_ajax.sh}"
LLAMA_PIDFILE="${AJAX_PIDFILE:-/tmp/llama-ajax.pid}"
MODEL_ALIAS="${AJAX_ALIAS:-Ajax}"
GATEWAY_PIDFILE="/tmp/sensen.pid"
CONFIG_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/sensen"
CONFIG_FILE="${SENSEN_CONFIG:-$CONFIG_DIR/sensen.env}"
STATE_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/sensen"
GATEWAY_LOG="$STATE_DIR/sensen.log"

log() { printf '[ajax-stack] %s\n' "$*"; }

usage() {
  cat <<'EOF'
Usage: start_stack.sh [--status|--stop]

  (no args)  Start Ajax on loopback and SenSen on 1234.
             The first SenSen launch builds the release binary (allow up to 180 seconds).
  --status   Show Ajax and SenSen health and PID file state.
  --stop     Stop only this profile's SenSen and loopback Ajax server.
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

# True only for this stack's SenSen: the Rust binary (target/release/sensen
# or an installed sensen), the run_sensen.sh wrapper while the first build
# is still running, or the SenSen process from the previous release for rollback.
is_gateway_process() {
  local pid="${1:-}" cmd exe first
  cmd="$(pid_cmdline "$pid")"
  [[ -n "$cmd" ]] || return 1
  [[ "$cmd" == *"$PROJECT_DIR/run_sensen.sh"* ]] && return 0
  read -r first _ <<<"$cmd" || true
  [[ "${first##*/}" == "sensen" ]] && return 0
  [[ "$cmd" == *"-m sensen"* ]] && return 0
  if [[ -r "/proc/$pid/exe" ]]; then
    exe="$(readlink -f "/proc/$pid/exe" 2>/dev/null || true)"
    exe="${exe% (deleted)}"
    [[ "${exe##*/}" == "sensen" ]] && return 0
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

GATEWAY_PORT="$(env_value SENSEN_PORT 1234)"
UPSTREAM_URL="$(env_value SENSEN_UPSTREAM http://127.0.0.1:8181)"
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

model_alias_matches() {
  curl -fsS -m 2 "http://127.0.0.1:${MODEL_PORT}/v1/models" 2>/dev/null | grep -Fq "\"${MODEL_ALIAS}\""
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
  allow="$(env_value SENSEN_ALLOW_NO_AUTH 0)"
  token="$(env_value SENSEN_TOKEN "")"
  if [[ "$allow" != "1" && -z "$token" ]]; then
    if ! token="$(random_token)"; then
      log "ERROR: could not generate a token from /dev/urandom (need od or xxd plus tr)."
      exit 1
    fi
    mkdir -p "$(dirname "$CONFIG_FILE")"
    if [[ -f "$CONFIG_FILE" ]]; then
      ( umask 077; printf '\nSENSEN_TOKEN=%s\n' "$token" >> "$CONFIG_FILE" )
    else
      ( umask 077; printf '# SenSen\nSENSEN_TOKEN=%s\n' "$token" > "$CONFIG_FILE" )
    fi
    chmod 600 "$CONFIG_FILE" 2>/dev/null || true
    generated=1
  fi
  if [[ "$generated" == "1" ]]; then
    log "Generated SenSen token: $token"
    log "Set your client's API key to this token. It is saved in $CONFIG_FILE."
  elif [[ "$allow" == "1" ]]; then
    log "WARNING: SenSen authentication is disabled by SENSEN_ALLOW_NO_AUTH=1."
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
        stop_pid "$pid" "SenSen"
        rm -f "$GATEWAY_PIDFILE"
      else
        log "Refusing to stop pid $pid: not SenSen."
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
      if [[ -n "$MODEL_PORT" && "$cmd" == *"llama-server"* && "$cmd" == *"--host 127.0.0.1"* && "$cmd" == *"--port ${MODEL_PORT}"* && "$cmd" == *"--alias ${MODEL_ALIAS}"* ]]; then
        stop_pid "$pid" "loopback Ajax server on port ${MODEL_PORT}"
        rm -f "$LLAMA_PIDFILE"
      else
        log "Leaving llama-server pid $pid alone: it is not this stack's Ajax server."
      fi
    else
      rm -f "$LLAMA_PIDFILE"
    fi
  fi
}

status_stack() {
  local gateway_code model_code pid
  gateway_code="$(http_code "http://127.0.0.1:${GATEWAY_PORT}/memory/healthz")"
  log "SenSen port ${GATEWAY_PORT}: /memory/healthz HTTP ${gateway_code:-000}"
  log "Upstream: ${UPSTREAM_URL}"
  if resolve_upstream; then
    model_code="$(http_code "http://127.0.0.1:${MODEL_PORT}/health")"
    log "Model port ${MODEL_PORT}: /health HTTP ${model_code:-000}"
    if [[ "$model_code" == "200" ]]; then
      if model_alias_matches; then
        log "Model alias: ${MODEL_ALIAS} (matches)"
      else
        log "ERROR: model port ${MODEL_PORT} is serving a different model (expected alias ${MODEL_ALIAS})."
      fi
    fi
  else
    log "Stack launcher only manages a local upstream at http://127.0.0.1:<port>."
  fi
  if [[ -f "$GATEWAY_PIDFILE" ]]; then
    pid="$(cat "$GATEWAY_PIDFILE" 2>/dev/null || true)"
    pid_alive "$pid" && log "SenSen pid: $pid" || log "SenSen pid file is stale."
  fi
  if [[ -f "$LLAMA_PIDFILE" ]]; then
    pid="$(cat "$LLAMA_PIDFILE" 2>/dev/null || true)"
    pid_alive "$pid" && log "Model pid: $pid" || log "Model pid file is stale."
  fi
  log "Config: $CONFIG_FILE"
  log "SenSen log: $GATEWAY_LOG"
}

run_start() {
  resolve_upstream || {
    log "ERROR: stack launcher only supports SENSEN_UPSTREAM=http://127.0.0.1:<port> (got ${UPSTREAM_URL})."
    log "       Use run_sensen.sh with a hand-started upstream for other addresses."
    exit 1
  }

  local gateway_code health_code gateway_up=0 model_code
  gateway_code="$(http_code "http://127.0.0.1:${GATEWAY_PORT}/memory/healthz")"
  if [[ "$gateway_code" == "200" || "$gateway_code" == "503" ]]; then
    gateway_up=1
  elif [[ -n "$gateway_code" && "$gateway_code" != "000" ]]; then
    log "ERROR: port ${GATEWAY_PORT} is occupied by a non-SenSen service (HTTP ${gateway_code} on /memory/healthz). Stop it first."
    exit 1
  else
    health_code="$(http_code "http://127.0.0.1:${GATEWAY_PORT}/health")"
    if [[ -n "$health_code" && "$health_code" != "000" ]]; then
      log "ERROR: port ${GATEWAY_PORT} is occupied by a service that is not SenSen (HTTP ${health_code} on /health)."
      log "       If a direct model is running there, stop it first: kill \$(cat ${LLAMA_PIDFILE})"
      exit 1
    fi
  fi

  if [[ "$gateway_up" != "1" ]]; then
    ensure_config_and_token
  fi

  model_code="$(http_code "http://127.0.0.1:${MODEL_PORT}/health")"
  if [[ "$model_code" == "200" ]]; then
    if model_alias_matches; then
      log "Ajax model already healthy on 127.0.0.1:${MODEL_PORT}; reusing it."
    else
      log "ERROR: port ${MODEL_PORT} is serving a different model (expected alias '${MODEL_ALIAS}')."
      log "       Stop the other stack first; a profile does not take over another model's port."
      exit 1
    fi
  else
    if [[ -n "$model_code" && "$model_code" != "000" ]]; then
      log "ERROR: port ${MODEL_PORT} is already responding (HTTP ${model_code}); stop it first."
      exit 1
    fi
    if [[ ! -f "$AJAX_SCRIPT" ]]; then
      log "ERROR: model launcher not found: $AJAX_SCRIPT"
      exit 1
    fi
    log "Starting Ajax model server on 127.0.0.1:${MODEL_PORT}..."
    if ! AJAX_PORT="$MODEL_PORT" AJAX_BIND="127.0.0.1" AJAX_ALIAS="$MODEL_ALIAS" AJAX_PIDFILE="$LLAMA_PIDFILE" bash "$AJAX_SCRIPT"; then
      log "ERROR: Ajax model launcher failed."
      exit 1
    fi
    if [[ "$(http_code "http://127.0.0.1:${MODEL_PORT}/health")" != "200" ]] || ! model_alias_matches; then
      log "ERROR: Ajax model server is not healthy with alias '${MODEL_ALIAS}' after launch."
      exit 1
    fi
  fi

  if [[ "$gateway_up" != "1" ]]; then
    log "Starting SenSen on 0.0.0.0:${GATEWAY_PORT} with upstream ${UPSTREAM_URL}..."
    mkdir -p "$STATE_DIR"
    (
      cd "$PROJECT_DIR"
      setsid nohup env SENSEN_CONFIG="$CONFIG_FILE" "$PROJECT_DIR/run_sensen.sh" >>"$GATEWAY_LOG" 2>&1 &
      echo $! >"$GATEWAY_PIDFILE"
    )
  fi

  local i code pid
  # First launch may need to compile the Rust release binary; allow 180 seconds.
  for i in $(seq 1 900); do
    code="$(http_code "http://127.0.0.1:${GATEWAY_PORT}/memory/healthz")"
    if [[ "$code" == "200" ]]; then
      log "Stack ready."
      log "SenSen: http://0.0.0.0:${GATEWAY_PORT}/v1"
      log "Upstream: ${UPSTREAM_URL} (model alias: ${MODEL_ALIAS})"
      log "Config: $CONFIG_FILE"
      log "SenSen log: $GATEWAY_LOG"
      return 0
    fi
    if [[ "$gateway_up" != "1" && -f "$GATEWAY_PIDFILE" ]]; then
      pid="$(cat "$GATEWAY_PIDFILE" 2>/dev/null || true)"
      if ! pid_alive "$pid"; then
        log "ERROR: SenSen process exited during startup. Log tail:"
        tail -n 20 "$GATEWAY_LOG" 2>/dev/null || true
        return 1
      fi
    fi
    sleep 0.2
  done
  log "ERROR: SenSen did not become healthy within 180 seconds (includes any first Rust release build). Log tail:"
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
