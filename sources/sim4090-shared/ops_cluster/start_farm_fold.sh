#!/bin/bash
# Start single fold_clothes farm worker (GPU3 -> 6011) with latest shared farm_rollout; no auto-restart suppression? wrapper loops, but we watch.
set -uo pipefail
OPS=/mnt/public/hhx/Sim/ops_cluster
L=/opt/rd_home/logs
LOG=$L/start_farm_fold.log
exec >> "$LOG" 2>&1
echo "=== start_farm_fold $(date +%F_%T) ==="
echo "farm_md5=$(md5sum /mnt/public/hhx/Sim/farm_rollout.py | awk '{print $1}')"
for pid in $(pgrep -f "w_farm_node2\.sh" 2>/dev/null); do echo "kill old wrapper $pid"; kill -9 "$pid" 2>/dev/null; done
for pid in $(pgrep -f "farm_rollout\.py" 2>/dev/null); do echo "kill old rollout $pid"; kill -9 "$pid" 2>/dev/null; done
sleep 2
: > "$L/v2_farm_fold_clothes.log"
setsid nohup env RD_FARM_RECORD=1 RD_MEDIA_ROOT=/opt/rd_media RD_OBS_SHRINK=2 bash "$OPS/w_farm_node2.sh" 3 fold_clothes 0 "0-199" 6011 "$L/v2_farm_fold_clothes.log" > "$L/v2_farm_fold_clothes_wrap.log" 2>&1 < /dev/null &
sleep 15
echo "=== procs ==="; pgrep -af "farm_rollout\.py|w_farm_node2\.sh" | cut -c1-125
echo "=== load=$(cut -d' ' -f1-3 /proc/loadavg) ==="
echo "started $(date +%H:%M:%S)"
