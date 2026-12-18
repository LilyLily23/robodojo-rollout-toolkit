#!/usr/bin/env bash
set -euo pipefail
umask 077
runtime=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mode=()
if [[ ${1:-} == --physics-only ]]; then
    mode+=(--physics-only)
    shift
fi
if [[ ${1:-} == --dev-gpu ]]; then
    if [[ $# -ne 2 || ! ${2:-} =~ ^[0-9]+$ ]]; then
        printf 'Usage: %s [--physics-only] --dev-gpu GPU\n' "$0" >&2
        exit 2
    fi
    used_and_util=$(nvidia-smi -i "$2" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
    read -r used util <<<"${used_and_util//,/}"
    if [[ ! $used =~ ^[0-9]+$ || ! $util =~ ^[0-9]+$ ]] || (( used > 8 || util != 0 )); then
        printf 'GPU %s is busy (%s).\n' "$2" "$used_and_util" >&2
        exit 3
    fi
elif [[ $# -ne 0 ]]; then
    printf 'Usage: %s [--physics-only] [--dev-gpu GPU]\n' "$0" >&2
    exit 2
fi
mkdir -p "$runtime/checks"
work=$(mktemp -d "$runtime/checks/$(hostname -s)-$(date +%Y%m%dT%H%M%S)-XXXXXX")
cd "$work"
printf 'Smoke log %s\n' "$work/smoke.log"
status=0
/usr/bin/time -f 'TASK_ELAPSED_SEC=%e TASK_MAX_RSS_KIB=%M EXIT=%x' \
    timeout --signal=TERM --kill-after=12s 195s "$runtime/run.sh" "$@" "$runtime/check_sim.py" "${mode[@]}" >smoke.log 2>&1 || status=$?
awk '/GPU host|_OK|ISAAC_STARTED|SIM_SMOKE|SIM_CLEANUP|TASK_|Simulation App Startup Complete/ {print}' smoke.log
if (( status != 0 )); then exit "$status"; fi
awk '$0 == "SIM_SMOKE_PASS" { passed = 1 } END { exit !passed }' smoke.log
