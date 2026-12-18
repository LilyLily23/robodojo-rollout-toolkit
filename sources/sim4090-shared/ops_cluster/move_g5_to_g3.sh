#!/bin/bash
# Move the unstable worker (GPU5/7231 slots5,7) to free GPU3 (suspect GPU5 env) after repeat SIGSEGV.
set -uo pipefail
OPS=/mnt/public/hhx/Sim/ops_cluster
L=/opt/rd_home/logs
LOG=$L/move_g5_to_g3.log
exec >> "$LOG" 2>&1
echo "=== move_g5_to_g3 $(date +%F_%T) ==="
kill_tree(){ local r=$1 c; for c in $(ps -eo pid,ppid | awk -v r="$r" '$2==r{print $1}'); do kill_tree "$c"; done; kill -9 "$r" 2>/dev/null; }
for pid in $(ps -eo pid,args | grep -F "cluster_worker.sh" | grep -F "insert_tubes 7231 5,7" | grep -v grep | awk '{print $1}'); do echo "stop g5 worker $pid"; kill_tree "$pid"; done
sleep 4
for pid in $(ps -eo pid,args | grep -E "run_tcurve|takeover_rollout" | grep -v grep | awk '{print $1}'); do kill -9 "$pid" 2>/dev/null; done
sleep 2
rm -f /tmp/rd_strike_* 2>/dev/null
bash "$OPS/purge_kit_state.sh"
setsid nohup env RD_BATCH=4 RD_OBS_SHRINK=2 bash "$OPS/w_tk_node2.sh" 3 insert_tubes 7231 "5,7" 8 > "$L/w_tk_g3_p7231_s5-7.log" 2>&1 < /dev/null &
sleep 20
echo "=== workers ==="; ps -eo pid,etime,args | grep "bash /mnt/public/hhx/Sim/ops/cluster_worker.sh" | grep -v grep | cut -c1-115
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader
echo "=== done $(date +%H:%M:%S) ==="
