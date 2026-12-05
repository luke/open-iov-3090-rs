#!/usr/bin/env bash
set -euo pipefail
export PATH="/Users/luke/.cargo/bin:$PATH"
exec /Users/luke/Developer/claude/open-iov-ga102/rust-core-tools/verus/verus "$@"
