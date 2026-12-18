#!/bin/bash
# launch_snap_lanes.sh <jobs.json> <outroot> <nlanes> <gpu> <gpu> ...
set -uo pipefail
FIX=/mnt/public/hhx/Sim/v2/_r1124_fix
JOBS=${1:?}; OUT=${2:?}; NL=${3:?}; shift 3
mkdir -p "$OUT/logs"
i=0
for g in "$@"; do
  setsid nohup bash "$FIX/snap_lane.sh" "$g" "$JOBS" "$OUT" "$i" "$NL" \
    >> "$OUT/logs/snapboot_${i}.log" 2>&1 < /dev/null &
  echo "launched snap lane=$i gpu=$g pid=$!"
  i=$((i+1))
done
