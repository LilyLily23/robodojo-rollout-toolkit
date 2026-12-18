#!/usr/bin/env bash
set -euo pipefail
capture=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
exec python3 -B "$capture/launch_rollout.py" "$@"
