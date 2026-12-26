#!/usr/bin/env bash
set -euo pipefail

# Foreground launcher for the memory gateway. The stack launcher and a future
# user service can background this script. It never touches the model server.

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="${MEMORY_CONFIG:-${XDG_CONFIG_HOME:-$HOME/.config}/memory-gateway/gateway.env}"

if [[ ! -x "$PROJECT_DIR/.venv/bin/python" ]]; then
  if ! command -v uv >/dev/null 2>&1; then
    echo "uv is required to create the gateway virtual environment" >&2
    exit 1
  fi
  uv sync --project "$PROJECT_DIR"
fi

umask 077
export MEMORY_CONFIG="$CONFIG_FILE"
exec "$PROJECT_DIR/.venv/bin/python" -m memory_gateway
