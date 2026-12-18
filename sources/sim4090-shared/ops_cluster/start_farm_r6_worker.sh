#!/bin/bash
# Start farm r6 pour worker on gpu7 (RD_ROOT fixed), server 6012.
set -uo pipefail
L=/opt/rd_home/logs
exec >> "$L/start_farm_r6.log" 2>&1
echo "=== start_farm_r6_worker $(date +%F_%T) ==="
for pid in $(pgrep -f "farm_rollout\.py --task pour_liquid_into_cup" 2>/dev/null); do [ "$pid" = "$$" ] && continue; echo "kill old worker $pid"; kill -9 "$pid" 2>/dev/null; done
sleep 2
setsid nohup env RD_ROOT=/mnt/public/hhx/Sim/projects/RoboDojo \
  RD_FARM_RECORD=1 RD_MEDIA_ROOT=/opt/rd_media_r6 RD_OBS_SHRINK=2 CUDA_VISIBLE_DEVICES=7 \
  /mnt/public/cwy/robodojo-x1pro/env/bin/python /mnt/public/hhx/Sim/farm_rollout.py \
  --task pour_liquid_into_cup --selector 0 --layouts 0-99 --server 6012 \
  --out /mnt/public/hhx/Sim/v2/farm_sync/node2_r6 --headless --enable_cameras \
  > "$L/farm_r6_pour.log" 2>&1 < /dev/null &
echo "worker started (RD_ROOT fixed)"
sleep 15
pgrep -af "farm_rollout\.py" | grep -v pgrep | cut -c1-120
echo "log_head:"; head -5 "$L/farm_r6_pour.log" 2>/dev/null | cut -c1-180
echo "6012=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:6012/)"
