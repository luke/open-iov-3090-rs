#!/usr/bin/env bash
set -euo pipefail
export PATH="/Users/luke/.cargo/bin:$PATH"
exec cargo kani "$@"
