#!/bin/bash
# Restart 4 bowls workers with DISTINCT slot lists (distinct batch logs; claims still prevent dup work).
set -uo pipefail
OPS=/mnt/public/hhx/Sim/ops_cluster
L=/opt/rd_home/logs
kill_subtree(){ local r=$1 c; for c in $(ps -eo pid,ppid | awk -v r="$r" '$2==r{print $1}'); do kill_subtree "$c"; done; kill -TERM "$r" 2>/dev/null; }
for pid in $(ps -eo pid,args | grep -F "cluster_worker.sh" | grep -F "stack_bowls_random" | grep -v grep | awk '{print $1}'); do kill_subtree "$pid"; done
sleep 4
for pid in $(ps -eo pid,args | grep -E "run_tcurve|takeover_rollout" | grep -v grep | awk '{print $1}'); do kill -9 "$pid" 2>/dev/null; done
sleep 2
echo "left=$(ps -eo args | grep -F 'cluster_worker.sh' | grep -v grep | wc -l)"
setsid nohup env RD_BATCH=4 RD_OBS_SHRINK=2 bash "$OPS/w_bowls_node2.sh" 6 7223 "0,1,2,3" 8 > "$L/w_bowls_w1_g6_7223.log" 2>&1 < /dev/null &
setsid nohup env RD_BATCH=4 RD_OBS_SHRINK=2 bash "$OPS/w_bowls_node2.sh" 7 7224 "4,5" 8 > "$L/w_bowls_w2_g7_7224.log" 2>&1 < /dev/null &
setsid nohup env RD_BATCH=4 RD_OBS_SHRINK=2 bash "$OPS/w_bowls_node2.sh" 4 7225 "6,7" 8 > "$L/w_bowls_w3_g4_7225.log" 2>&1 < /dev/null &
setsid nohup env RD_BATCH=4 RD_OBS_SHRINK=2 bash "$OPS/w_bowls_node2.sh" 3 7226 "0,1,2,3,4,5,6,7" 8 > "$L/w_bowls_w4_g3_7226.log" 2>&1 < /dev/null &
sleep 25
echo "=== workers ==="; ps -eo pid,etime,args | grep "bash /mnt/public/hhx/Sim/ops/cluster_worker.sh" | grep -v grep | cut -c1-118
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader
