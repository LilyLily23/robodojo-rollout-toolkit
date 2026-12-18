#!/bin/bash
# Retry farm r6 worker with RD_KIT_ARGS (same as working WallX takeover clients) to fix replicator overscan NoneType.
set -uo pipefail
L=/opt/rd_home/logs
exec >> "$L/start_farm_r6.log" 2>&1
echo "=== start_farm_r6_worker_kitargs $(date +%F_%T) ==="
for pid in $(pgrep -f "farm_rollout\.py" 2>/dev/null); do [ "$pid" = "$$" ] && continue; echo "kill old worker $pid"; kill -9 "$pid" 2>/dev/null; done
sleep 2
KITARGS="--/renderer/activeGpu=7 --/physics/cudaDevice=0 --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/rtx/multiGpu/enabled=false --/app/asyncRendering=false --/app/settings/persistent=false"
setsid nohup env RD_ROOT=/mnt/public/hhx/Sim/projects/RoboDojo \
  RD_FARM_RECORD=1 RD_MEDIA_ROOT=/opt/rd_media_r6 RD_OBS_SHRINK=2 CUDA_VISIBLE_DEVICES=7 \
  RD_KIT_ARGS="$KITARGS" \
  HOME=/opt/rd_home/w_farm_g7 \
  /mnt/public/cwy/robodojo-x1pro/env/bin/python /mnt/public/hhx/Sim/farm_rollout.py \
  --task pour_liquid_into_cup --selector 0 --layouts 0-99 --server 6012 \
  --out /mnt/public/hhx/Sim/v2/farm_sync/node2_r6 --headless --enable_cameras \
  > "$L/farm_r6_pour.log" 2>&1 < /dev/null &
echo "worker started with RD_KIT_ARGS"
sleep 5; pgrep -af "farm_rollout\.py" | grep -v pgrep | cut -c1-120
