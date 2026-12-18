#!/bin/bash
# Start 2 farm workers (fold_clothes GPU3, pour_liquid_into_cup GPU4) via updated farm_rollout; kill old fold worker first.
set -uo pipefail
OPS=/mnt/public/hhx/Sim/ops_cluster
L=/opt/rd_home/logs
LOG=$L/start_farm2.log
exec >> "$LOG" 2>&1
echo "=== start_farm2 $(date +%F_%T) ==="
# kill any old farm workers/wrappers by pid (safe patterns inside this file)
for pid in $(ps -eo pid,args | grep -F "farm_rollout.py" | grep -v grep | grep -v "start_farm2" | awk '{print $1}'); do echo "kill old rollout $pid"; kill -9 "$pid" 2>/dev/null; done
for pid in $(ps -eo pid,args | grep -F "w_farm_node2.sh" | grep -v grep | awk '{print $1}'); do echo "kill old wrapper $pid"; kill -9 "$pid" 2>/dev/null; done
sleep 3
setsid nohup env RD_FARM_RECORD=1 RD_MEDIA_ROOT=/opt/rd_media RD_OBS_SHRINK=2 bash "$OPS/w_farm_node2.sh" 3 fold_clothes 0 "0-199" 6011 "$L/v2_farm_fold_clothes.log" > "$L/v2_farm_fold_clothes_wrap.log" 2>&1 < /dev/null &
echo "started fold_clothes gpu=3"
sleep 3
setsid nohup env RD_FARM_RECORD=1 RD_MEDIA_ROOT=/opt/rd_media RD_OBS_SHRINK=2 bash "$OPS/w_farm_node2.sh" 4 pour_liquid_into_cup 0 "0-199" 6011 "$L/v2_farm_pour_liquid.log" > "$L/v2_farm_pour_liquid_wrap.log" 2>&1 < /dev/null &
echo "started pour_liquid_into_cup gpu=4"
sleep 20
echo "=== farm procs ==="; ps -eo pid,etime,args | grep -E "farm_rollout.py|w_farm_node2.sh" | grep -v grep | cut -c1-125
echo "=== done $(date +%H:%M:%S) ==="
