#!/bin/bash
# Try farm r6 worker with backup farm_rollout (Oct30, known-good) to bypass current annotator/camera regression.
set -uo pipefail
L=/opt/rd_home/logs
exec >> "$L/start_farm_r6.log" 2>&1
echo "=== start_farm_r6_worker_oldpy $(date +%F_%T) ==="
PYFILE=/mnt/public/hhx/Sim/farm_rollout.py.bak_20261030_1825
md5sum "$PYFILE"
for pid in $(pgrep -f "farm_rollout\.py" 2>/dev/null); do [ "$pid" = "$$" ] && continue; echo "kill old worker $pid"; kill -9 "$pid" 2>/dev/null; done
sleep 2
setsid nohup env RD_ROOT=/mnt/public/hhx/Sim/projects/RoboDojo \
  RD_FARM_RECORD=1 RD_MEDIA_ROOT=/opt/rd_media_r6 RD_OBS_SHRINK=2 CUDA_VISIBLE_DEVICES=7 \
  /mnt/public/cwy/robodojo-x1pro/env/bin/python "$PYFILE" \
  --task pour_liquid_into_cup --selector 0 --layouts 0-99 --server 6012 \
  --out /mnt/public/hhx/Sim/v2/farm_sync/node2_r6 --headless --enable_cameras \
  > "$L/farm_r6_pour.log" 2>&1 < /dev/null &
echo "worker started with backup farm_rollout"
sleep 5
pgrep -af "farm_rollout" | grep -v pgrep | cut -c1-120
