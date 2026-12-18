#!/bin/bash
# Relaunch bowls workers + smoke with correct pacing: per-step update_obs + get_action per 48-step chunk (interval=1).
set -uo pipefail
OPS=/mnt/public/hhx/Sim/ops_cluster
L=/opt/rd_home/logs
kill_subtree(){ local r=$1 c; for c in $(ps -eo pid,ppid | awk -v r="$r" '$2==r{print $1}'); do kill_subtree "$c"; done; kill -TERM "$r" 2>/dev/null; }
for pid in $(ps -eo pid,args | grep -F "cluster_worker.sh" | grep -F "stack_bowls_random" | grep -v grep | awk '{print $1}'); do kill_subtree "$pid"; echo "killed bowls worker $pid"; done
for pid in $(ps -eo pid,args | grep -F "smoke_bowls.sh" | grep -v grep | awk '{print $1}'); do kill_subtree "$pid"; echo "killed smoke $pid"; done
sleep 4
for pid in $(ps -eo pid,args | grep -F "takeover_rollout.py --task stack_bowls_random" | grep -v grep | awk '{print $1}'); do kill -9 "$pid" 2>/dev/null; done
sleep 2
echo "after kill: cluster_workers=$(ps -eo args | grep "bash /mnt/public/hhx/Sim/ops/cluster_worker.sh" | grep -v grep | wc -l)"
echo "=== relaunch w1 GPU3/7218 + w3 GPU7/7222 + smoke GPU4/7221 (interval=1) ==="
setsid nohup env RD_EXPERT_OBS_INTERVAL=1 bash "$OPS/w_bowls_node2.sh" 3 7218 "0,1,2,3,4,5,6,7" 8 > "$L/w_bowls_w1_g3_7218.log" 2>&1 < /dev/null &
setsid nohup env RD_EXPERT_OBS_INTERVAL=1 bash "$OPS/w_bowls_node2.sh" 7 7222 "0,1,2,3,4,5,6,7" 8 > "$L/w_bowls_w3_g7_7222.log" 2>&1 < /dev/null &
sleep 2
setsid nohup env SMOKE_GPU=4 SMOKE_PORT=7221 RD_EXPERT_OBS_INTERVAL=1 bash "$OPS/smoke_bowls.sh" > "$L/smoke_bowls2.log" 2>&1 < /dev/null &
sleep 20
echo "=== procs ==="
ps -eo pid,etime,args | grep -E "[s]moke_bowls|[c]luster_worker.sh" | grep -v "insert_tubes" | cut -c1-118
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader
