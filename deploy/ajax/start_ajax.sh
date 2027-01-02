#!/usr/bin/env bash
set -euo pipefail
#
# Ajax-9B loader (direct llama-server via the LM Studio CUDA llama.cpp backend).
# Model: pewdsiepie/Ajax-9B-GGUF, Q4_K_M base + f32 adapter + f16 vision projector.
# The GGUF files live on the blue drive:
#   /mnt/blue/lmstudio-models/pewdsiepie/Ajax-9B-GGUF
#
# Default row: 6 GB RTX 2060, ctx 8192, auto GPU fit, flash-attn auto,
# MTP draft 3, adapter attached, vision projector enabled.
# Adjust with the AJAX_* environment variables below.
#
# Direct use:   ./deploy/ajax/start_ajax.sh
# Via SenSen:   ./deploy/ajax/start_stack.sh   (loopback model on 8181)
# Stop with:    kill $(cat /tmp/llama-ajax.pid)

MODEL_DIR="${AJAX_MODEL_DIR:-/mnt/blue/lmstudio-models/pewdsiepie/Ajax-9B-GGUF}"
MODEL_FILE="${AJAX_MODEL_FILE:-$MODEL_DIR/ajax-base-Q4_K_M.gguf}"
ADAPTER_FILE="${AJAX_ADAPTER_FILE:-$MODEL_DIR/ajax-adapter-f32.gguf}"
MMPROJ_FILE="${AJAX_MMPROJ_FILE:-$MODEL_DIR/mmproj-ajax-f16.gguf}"

ALIAS="${AJAX_ALIAS:-Ajax}"
BIND="${AJAX_BIND:-0.0.0.0}"
PROBE="127.0.0.1"
PORT="${AJAX_PORT:-1234}"
CTX="${AJAX_CTX:-8192}"
NGL="${AJAX_NGL:-auto}"
FIT="${AJAX_FIT:-on}"
CACHE_TYPE="${AJAX_CACHE_TYPE:-}"
FLASH_ATTN="${AJAX_FLASH_ATTN:-auto}"
SPEC_TOKENS="${AJAX_SPEC_TOKENS:-3}"
TEMP="${AJAX_TEMP:-1.0}"
TOP_P="${AJAX_TOP_P:-0.95}"
VISION="${AJAX_VISION:-1}"
MMPROJ_GPU="${AJAX_MMPROJ_GPU:-auto}"
PIDFILE="${AJAX_PIDFILE:-/tmp/llama-ajax.pid}"
LOG="${AJAX_LOG:-$HOME/.lmstudio/server-logs/manual/ajax-$(date +%Y%m%d-%H%M%S).log}"

log() { printf '[start-ajax] %s\n' "$*"; }

http_code() {
  curl -sS -m 2 -o /dev/null -w '%{http_code}' "$1" 2>/dev/null || true
}

model_lists_alias() {
  curl -fsS -m 2 "http://${PROBE}:${PORT}/v1/models" 2>/dev/null | grep -Fq "\"$ALIAS\""
}

# Stop a previous instance only when the pidfile still names an Ajax llama-server
# on this port. Never kill a different model or an unrelated process.
if [[ -f "$PIDFILE" ]]; then
  OLD_PID="$(cat "$PIDFILE" 2>/dev/null || true)"
  if [[ -n "${OLD_PID:-}" ]] && kill -0 "$OLD_PID" 2>/dev/null; then
    CMDLINE="$(tr '\0' ' ' < "/proc/$OLD_PID/cmdline" 2>/dev/null || true)"
    if [[ "$CMDLINE" == *"llama-server"* && "$CMDLINE" == *"--port ${PORT}"* && "$CMDLINE" == *"--alias ${ALIAS}"* ]]; then
      log "Stopping stale Ajax server (pid $OLD_PID) ..."
      kill "$OLD_PID" 2>/dev/null || true
      for _ in $(seq 1 30); do
        kill -0 "$OLD_PID" 2>/dev/null || break
        sleep 0.2
      done
      if kill -0 "$OLD_PID" 2>/dev/null; then
        log "Force killing pid $OLD_PID ..."
        kill -9 "$OLD_PID" 2>/dev/null || true
      fi
    else
      log "Leaving pid $OLD_PID alone: it is not an Ajax llama-server on port ${PORT}."
    fi
  fi
  rm -f "$PIDFILE"
fi

# Reuse a running Ajax, but never launch on top of a different model or service.
PORT_CODE="$(http_code "http://${PROBE}:${PORT}/health")"
if [[ "$PORT_CODE" == "200" ]]; then
  if model_lists_alias; then
    log "Ajax is already healthy on ${PROBE}:${PORT}; reusing it."
    exit 0
  fi
  log "ERROR: port ${PORT} is serving a different model (expected alias '${ALIAS}'). Stop it first."
  exit 1
elif [[ -n "$PORT_CODE" && "$PORT_CODE" != "000" ]]; then
  log "ERROR: port ${PORT} is already responding (HTTP ${PORT_CODE}); refusing to start a second server."
  exit 1
elif command -v ss >/dev/null 2>&1 && ss -ltnH "sport = :${PORT}" 2>/dev/null | grep -q .; then
  log "ERROR: port ${PORT} is already in use by another process. Stop it first."
  exit 1
fi

[[ -f "$MODEL_FILE" ]] || { log "ERROR: model file missing: $MODEL_FILE"; exit 1; }
[[ -f "$ADAPTER_FILE" ]] || { log "ERROR: adapter file missing: $ADAPTER_FILE"; exit 1; }
case "$VISION" in
  0) ;;
  1) [[ -f "$MMPROJ_FILE" ]] || { log "ERROR: mmproj file missing: $MMPROJ_FILE (set AJAX_VISION=0 for text-only)"; exit 1; } ;;
  *) log "ERROR: AJAX_VISION must be 0 or 1 (got '$VISION')."; exit 1 ;;
esac

# Use the same LM Studio CUDA llama.cpp backend as the other local launchers.
BACKENDS_DIR="${LMSTUDIO_HOME:-$HOME/.lmstudio}/extensions/backends"
BD="${AJAX_BACKEND:-}"
if [[ -z "$BD" ]]; then
  BD="$(find "$BACKENDS_DIR" -maxdepth 1 -mindepth 1 -type d -name 'llama.cpp-linux-x86_64-nvidia-cuda12-avx2-*' 2>/dev/null | sort -V | tail -n1)"
fi
VEND="$BACKENDS_DIR/vendor/linux-llama-cuda12-vendor-v1"
if [[ -z "$BD" || ! -x "$BD/llama-server" ]]; then
  log "ERROR: no LM Studio CUDA llama-server backend found under $BACKENDS_DIR"
  log "       Set AJAX_BACKEND to a backend directory containing llama-server."
  exit 1
fi
export LD_LIBRARY_PATH="$BD:$VEND:${LD_LIBRARY_PATH:-}"

if command -v nvidia-smi >/dev/null 2>&1; then
  log "VRAM before load: $(nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader)"
fi
mkdir -p "$(dirname "$LOG")"

ARGS=(
  --model "$MODEL_FILE"
  --alias "$ALIAS"
  --host "$BIND" --port "$PORT"
  --ctx-size "$CTX" --parallel 1
  --n-gpu-layers "$NGL"
  --fit "$FIT"
  --lora "$ADAPTER_FILE"
  --flash-attn "$FLASH_ATTN"
  --temp "$TEMP" --top-p "$TOP_P"
  --jinja
)
if [[ -n "$CACHE_TYPE" ]]; then
  ARGS+=(--cache-type-k "$CACHE_TYPE" --cache-type-v "$CACHE_TYPE")
fi
if [[ "$SPEC_TOKENS" =~ ^[1-9][0-9]*$ ]]; then
  ARGS+=(--spec-type draft-mtp --spec-draft-n-max "$SPEC_TOKENS")
fi
if [[ "$VISION" == "1" ]]; then
  ARGS+=(--mmproj "$MMPROJ_FILE" --image-max-tokens 1024)
  case "$MMPROJ_GPU" in
    0) ARGS+=(--no-mmproj-offload) ;;
    1) ARGS+=(--mmproj-offload) ;;
  esac
fi

log "Backend: ${BD##*/}"
log "Launching Ajax (pid file: $PIDFILE, log: $LOG) ..."
setsid nohup "$BD/llama-server" "${ARGS[@]}" >"$LOG" 2>&1 &
echo $! > "$PIDFILE"

READY=0
for i in $(seq 1 120); do
  if [[ "$(http_code "http://${PROBE}:${PORT}/health")" == "200" ]] && model_lists_alias; then
    log "READY after ${i}s"
    READY=1
    break
  fi
  if ! kill -0 "$(cat "$PIDFILE" 2>/dev/null || echo 0)" 2>/dev/null; then
    break
  fi
  sleep 1
done
if [[ "$READY" -ne 1 ]]; then
  log "ERROR: Ajax did not become ready within 120s (or exited). Log tail:"
  tail -n 30 "$LOG" 2>/dev/null || true
  exit 1
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  log "VRAM after load: $(nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader)"
fi
log "Model '${ALIAS}' live on ${BIND}:${PORT} (pid $(cat "$PIDFILE"))."
