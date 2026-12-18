#!/bin/bash
set -uo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
out=/mnt/public/hhx/Sim/v2/_tko_capture/out/snap
mkdir -p "$out/logs"
setsid nohup bash "$here/run_snap_rr.sh" "$@" >> "$out/logs/launch.log" 2>&1 < /dev/null &
echo "$(date -Is) launch_snap_rr gpu=$1 stem=$2 pid=$!" | tee -a "$out/logs/launch.log"
