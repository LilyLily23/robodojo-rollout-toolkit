#!/bin/bash
# Detach one multi-frame snapshot-only re-render.
# usage: launch_snap_rr_mf.sh <gpu> <stem>
set -uo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
out=/mnt/public/hhx/Sim/v2/_tko_capture/out/snap_mf
mkdir -p "$out"
setsid nohup bash "$here/run_snap_rr_mf.sh" "$@" >> "$out/launch.log" 2>&1 < /dev/null &
echo "$(date -Is) launch rr gpu=$1 stem=$2 pid=$!" | tee -a "$out/launch.log"
