#!/usr/bin/env bash
set -euo pipefail

# Foreground launcher for the Rust memory gateway. The stack launcher and a
# user service can background this script. It never touches the model server:
# start or reuse an upstream separately.

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="${MEMORY_CONFIG:-${XDG_CONFIG_HOME:-$HOME/.config}/memory-gateway/gateway.env}"
BINARY="$PROJECT_DIR/target/release/memory-gateway"
BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"

# Build only when the release binary is missing or older than the Rust inputs.
needs_build() {
  [[ -x "$BINARY" ]] || return 0
  local inputs=("$PROJECT_DIR/Cargo.toml")
  [[ -f "$PROJECT_DIR/Cargo.lock" ]] && inputs+=("$PROJECT_DIR/Cargo.lock")
  [[ -f "$PROJECT_DIR/build.rs" ]] && inputs+=("$PROJECT_DIR/build.rs")
  [[ -d "$PROJECT_DIR/src" ]] && inputs+=("$PROJECT_DIR/src")
  [[ -n "$(find "${inputs[@]}" -newer "$BINARY" -print -quit 2>/dev/null)" ]]
}

if needs_build; then
  if ! command -v cargo >/dev/null 2>&1; then
    echo "error: cargo is required to build the memory gateway (install a Rust toolchain, e.g. via rustup)" >&2
    exit 1
  fi
  if [[ ! "$BUILD_JOBS" =~ ^[1-9][0-9]*$ ]]; then
    echo "error: CARGO_BUILD_JOBS must be a positive integer (got '${CARGO_BUILD_JOBS:-}')" >&2
    exit 1
  fi
  echo "Building memory gateway release binary (jobs: $BUILD_JOBS)..." >&2
  if ! ( cd "$PROJECT_DIR" && cargo build --release --locked -j "$BUILD_JOBS" ); then
    echo "error: cargo build --release --locked failed; fix the build error and rerun." >&2
    exit 1
  fi
fi

if [[ ! -x "$BINARY" ]]; then
  echo "error: release binary not found or not executable: $BINARY" >&2
  exit 1
fi

umask 077
export MEMORY_CONFIG="$CONFIG_FILE"
exec "$BINARY"
