#!/bin/bash
# loop: sync only meta (episode.json/traj.npz) from v2/farm -> v2/farm_sync/node1 (for WallX batches)
set -uo pipefail
OUT=/mnt/public/hhx/Sim/v2/farm
MSYNC=/mnt/public/hhx/Sim/v2/farm_sync/node1
LOG=/opt/rd_home/logs/farm_meta_sync.log
mkdir -p "$MSYNC" "$(dirname "$LOG")"
while true; do
  ( cd "$OUT" && find . -type f \( -name episode.json -o -name traj.npz \) -exec cp --parents -f {} "$MSYNC/" \; ) >> "$LOG" 2>&1
  echo "[meta-sync] $(date +%H:%M:%S) n=$(find "$MSYNC" -name episode.json | wc -l)" >> "$LOG"
  sleep 60
done
