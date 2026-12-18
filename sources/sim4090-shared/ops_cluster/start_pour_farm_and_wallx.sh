#!/bin/bash
# 1) stop fold_clothes farm worker, start pour_liquid_into_cup selector1 (GPU3->6011)
# 2) start WallX eval worker on GPU4 (fold_clothes, SEL=2, EVAL_NUM=100, port 7241) with batch script
set -uo pipefail
OPS=/mnt/public/hhx/Sim/ops_cluster
L=/opt/rd_home/logs
LOG=$L/start_pour_farm_and_wallx.log
exec >> "$LOG" 2>&1
echo "=== start_pour_farm_and_wallx $(date +%F_%T) ==="
echo "farm_md5=$(md5sum /mnt/public/hhx/Sim/farm_rollout.py | awk '{print $1}')"
# stop fold farm worker/wrapper
for pid in $(pgrep -f "w_farm_node2\.sh" 2>/dev/null); do echo "kill farm wrapper $pid"; kill -9 "$pid" 2>/dev/null; done
for pid in $(pgrep -f "farm_rollout\.py" 2>/dev/null); do echo "kill farm rollout $pid"; kill -9 "$pid" 2>/dev/null; done
sleep 3
: > "$L/v2_farm_pour_liquid.log"
setsid nohup env RD_FARM_RECORD=1 RD_MEDIA_ROOT=/opt/rd_media RD_OBS_SHRINK=2 bash "$OPS/w_farm_node2.sh" 3 pour_liquid_into_cup 1 "0-199" 6011 "$L/v2_farm_pour_liquid.log" > "$L/v2_farm_pour_liquid_wrap.log" 2>&1 < /dev/null &
echo "started farm pour_liquid_into_cup selector1 gpu=3"
# WallX worker 1 on GPU4
mkdir -p /opt/rd_media_wallx/prod /mnt/public/hhx/Sim/v2/takeover_wallx/logs
setsid nohup bash /mnt/public/hhx/Sim/v2/takeover_wallx/scripts/eval_wallx_batch.sh 4 fold_clothes 2 100 7241 prod > "$L/wallx_g4_fold_sel2.log" 2>&1 < /dev/null &
echo "started WallX gpu4 fold_clothes sel2 eval100 port7241"
sleep 20
echo "=== procs ==="; pgrep -af "farm_rollout\.py|eval_wallx_batch|eval_client/main\.py" | cut -c1-125
echo "=== load=$(cut -d' ' -f1-3 /proc/loadavg) === GPU:"; nvidia-smi --query-gpu=index,memory.free --format=csv,noheader
echo "=== done $(date +%H:%M:%S) ==="
