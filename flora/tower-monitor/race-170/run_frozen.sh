#!/usr/bin/env bash
# Score a neutral episode manifest with the development-selected candidate.
set -euo pipefail
if [[ $# -ne 2 ]]; then
    printf 'Usage: bash %s MANIFEST_JSON NEW_OUTPUT_DIR\n' "$0" >&2
    exit 2
fi
track=$(realpath "$(dirname "$0")")
(
    cd "$track"
    sha256sum -c frozen.sha256
)
exec bash "$track/launch_omni.sh" "$1" "$2" omni-single --stride-steps 1 --on-fresh-frame
