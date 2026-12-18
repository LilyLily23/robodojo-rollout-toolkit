#!/bin/bash
# Start node2 farm for stack_bowls selector1: Pi_05 6011 on gpu7 (local ckpt), Isaac worker gpu3 (RD_FARM_RECORD=1).
set -uo pipefail
L=/opt/rd_home/logs
OPS=/mnt/public/hhx/Sim/ops_cluster
LOG=$L/start_stackbowls_farm.log
exec >> "$LOG" 2>&1
echo "=== start_stackbowls_farm $(date +%F_%T) ==="
echo "janitor_left=$(pgrep -fc 'kit_janitor\.sh' 2>/dev/null || echo 0)"
echo "farm_left=$(pgrep -fc 'farm_rollout\.py' 2>/dev/null || echo 0)"
# stop existing Pi_05 6011 (on old gpu) then start on gpu7 with local ckpt
for pid in $(pgrep -f "setup_policy_server\.py" 2>/dev/null); do echo "kill pi05 $pid"; kill -9 "$pid" 2>/dev/null; done
sleep 3
setsid nohup env XLA_MEM_FRACTION=0.7 PI05_CKPT=/opt/pi05_ckpt_local/RoboDojo-sim-arx_x5-joint-0 \
  bash /mnt/public/hhx/Sim/pi05_start.sh 7 6011 stack_bowls "$L/pi05_local_6011_g7.log" \
  > "$L/pi05_start_6011_g7.out" 2>&1 < /dev/null &
echo "pi05 6011 starting on gpu7"
# wait for 6011 ready (max 300s)
for i in $(seq 1 60); do c=$(curl -s -m 2 -o /dev/null -w '%{http_code}' http://127.0.0.1:6011/ 2>/dev/null); [ "$c" = "426" ] && { echo "6011 ready after $((i*5))s"; break; }; sleep 5; done
echo "6011_final=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:6011/)"
# start farm worker on gpu3
: > "$L/v2_farm_stack_bowls.log"
setsid nohup env RD_FARM_RECORD=1 RD_MEDIA_ROOT=/opt/rd_media RD_OBS_SHRINK=2 \
  bash "$OPS/w_farm_node2.sh" 3 stack_bowls 1 "0-84" 6011 "$L/v2_farm_stack_bowls.log" \
  > "$L/v2_farm_stack_bowls_wrap.log" 2>&1 < /dev/null &
echo "farm stack_bowls sel1 started gpu3 -> 6011"
sleep 15
echo "=== procs ==="; pgrep -af "farm_rollout\.py|setup_policy_server" | grep -v pgrep | cut -c1-110
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader
echo "load=$(cut -d' ' -f1-3 /proc/loadavg)"
echo "=== done $(date +%H:%M:%S) ==="
