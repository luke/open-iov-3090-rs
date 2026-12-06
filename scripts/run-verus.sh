#!/usr/bin/env bash
set -euo pipefail
if [ -d "$HOME/.cargo/bin" ]; then
  export PATH="$HOME/.cargo/bin:$PATH"
fi
VERUS_BIN="${VERUS_BIN:-$(command -v verus || true)}"
if [ -z "$VERUS_BIN" ]; then
  echo "error: verus not found on PATH; install Verus or set VERUS_BIN=/path/to/verus" >&2
  exit 1
fi
exec "$VERUS_BIN" "$@"
