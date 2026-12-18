#!/bin/bash
# Sync small farm meta (episode.json / traj.npz) to /mnt/public/hhx/Sim/v2/farm_sync/node2/<task>/ (rate-limited).
# Media stays local (/opt/rd_media). Runs forever; logs to /opt/rd_home/logs/farm_meta_sync.log
set -uo pipefail
SRC=/mnt/public/hhx/Sim/v2/farm
DST=/mnt/public/hhx/Sim/v2/farm_sync/node2
LOG=/opt/rd_home/logs/farm_meta_sync.log
mkdir -p "$DST"
while true; do
  for d in "$SRC"/*/selector*/; do
    [ -d "$d" ] || continue
    task=$(basename "$(dirname "$d")")
    sel=$(basename "$d")
    mkdir -p "$DST/$task/$sel"
    rsync -a --bwlimit=2000 --include='*/' --include='episode.json' --include='traj.npz' --exclude='*' "$d" "$DST/$task/$sel/" >/dev/null 2>&1
  done
  echo "$(date +%H:%M:%S) sync_ok files=$(find "$DST" -name '*.json' -o -name '*.npz' 2>/dev/null | wc -l)" >> "$LOG"
  sleep 60
done
