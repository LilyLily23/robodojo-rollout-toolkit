#!/bin/bash
# keep the r1124 farm lanes alive (they die every ~40 min with PhysX "Scene state is corrupted").
# keep_farm.sh <spec> ... where spec = gpu:pass:task:selector
set -uo pipefail
OPS=/mnt/public/hhx/Sim/v2/farm_r1124/ops
LOG=/mnt/public/hhx/Sim/v2/farm_r1124/logs/keeper.log
mkdir -p "$(dirname "$LOG")"
echo "[keeper $(date -Is)] start lanes=$*" >> "$LOG"
while true; do
  for spec in "$@"; do
    IFS=: read -r g p t s <<< "$spec"
    if ! pgrep -f "farm_rollout_r1124.py --task $t --selector $s " > /dev/null 2>&1; then
      echo "[keeper $(date -Is)] lane g$g $p $t s$s DEAD -> relaunch" >> "$LOG"
      bash "$OPS/launch_farm.sh" "$g" 6410 "$p" "$t" "$s" >> "$LOG" 2>&1
      sleep 45
    fi
  done
  sleep 60
done
