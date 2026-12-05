#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "==> [1/4] cargo test (--offline)"
cargo test --offline

echo "==> [2/4] cargo clippy (--offline, all-targets, -D warnings)"
cargo clippy --offline --all-targets -- -D warnings

VERUS_BIN="${VERUS_BIN:-$(command -v verus || true)}"
if [ -n "$VERUS_BIN" ]; then
  echo "==> [3/4] verus core/src/lib.rs"
  "$VERUS_BIN" core/src/lib.rs --crate-type=lib
else
  echo "==> [3/4] verus: SKIPPED (set VERUS_BIN or add verus to PATH to machine-check proofs)"
fi

if command -v cargo-kani >/dev/null 2>&1 && [ -d "$ROOT/ffi" ]; then
  echo "==> [4/4] cargo kani -p vgpu-ffi"
  cargo kani -p vgpu-ffi
else
  echo "==> [4/4] cargo kani: SKIPPED (kani not on PATH or ffi crate not yet added)"
fi
