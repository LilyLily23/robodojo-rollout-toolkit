#!/bin/bash
# Switch node2 from 3 it workers to 3 stack_bowls_random workers (Lead 17:35).
# GPU6->7223(6012), GPU7->7224(6013), GPU4->7225(6014); farm keeps GPU5; auto_sweep paused.
set -uo pipefail
OPS=/mnt/public/hhx/Sim/ops_cluster
L=/opt/rd_home/logs
CHECK=/opt/rd_home/s4_ops/r2si_port_check.sh
kill_subtree(){ local r=$1 c; for c in $(ps -eo pid,ppid | awk -v r="$r" '$2==r{print $1}'); do kill_subtree "$c"; done; kill -TERM "$r" 2>/dev/null; }
echo "=== switch_node2_to_bowls $(date +%F_%T) ==="
echo "--- pause auto_sweep (node2 no longer runs grid workers) ---"
for pid in $(ps -eo pid,args | grep -F "auto_sweep_node2.sh" | grep -v grep | awk '{print $1}'); do echo "kill auto_sweep $pid"; kill -TERM "$pid" 2>/dev/null; done
echo "--- port check 7223/7224/7225 (LINK-OK required) ---"
if [ -x "$CHECK" ]; then
  timeout 180 env PY=/mnt/public/cwy/robodojo-x1pro/env/bin/python XPL=/mnt/public/hhx/Sim/projects/RoboDojo/XPolicyLab OPS=/opt/rd_home/s4_ops bash "$CHECK" 7223 7224 7225 2>&1 | tail -6
else
  echo "WARN: $CHECK missing; fallback curl checks"
  for p in 7223 7224 7225; do echo "curl $p=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:$p/)"; done
fi
echo "--- stop all node2 cluster_workers (3 it + current bowls) ---"
for pid in $(ps -eo pid,args | grep -F "ops/cluster_worker.sh" | grep -v grep | awk '{print $1}'); do echo "kill worker $pid $(ps -eo args -p $pid | cut -c1-90 | tail -1)"; kill_subtree "$pid"; done
sleep 5
for pid in $(ps -eo pid,args | grep -E "run_tcurve|takeover_rollout" | grep -v grep | awk '{print $1}'); do kill -9 "$pid" 2>/dev/null; done
sleep 2
echo "workers_left=$(ps -eo args | grep -F 'ops/cluster_worker.sh' | grep -v grep | wc -l)"
echo "--- clear stale bowls claims (no live owner now) ---"
find /mnt/public/hhx/Sim/takeover/stack_bowls_random -name ".claim" -type d 2>/dev/null | while read -r c; do echo "rm claim $c"; rm -rf "$c"; done
echo "claims_left=$(find /mnt/public/hhx/Sim/takeover/stack_bowls_random -name '.claim' 2>/dev/null | wc -l)"
echo "--- start 3 bowls workers (dedicated GPUs) ---"
setsid nohup env RD_BATCH=4 RD_OBS_SHRINK=2 bash "$OPS/w_bowls_node2.sh" 6 7223 "0,1,2,3,4,5,6,7" 8 > "$L/w_bowls_w1_g6_7223.log" 2>&1 < /dev/null &
setsid nohup env RD_BATCH=4 RD_OBS_SHRINK=2 bash "$OPS/w_bowls_node2.sh" 7 7224 "0,1,2,3,4,5,6,7" 8 > "$L/w_bowls_w2_g7_7224.log" 2>&1 < /dev/null &
setsid nohup env RD_BATCH=4 RD_OBS_SHRINK=2 bash "$OPS/w_bowls_node2.sh" 4 7225 "0,1,2,3,4,5,6,7" 8 > "$L/w_bowls_w3_g4_7225.log" 2>&1 < /dev/null &
sleep 30
echo "=== workers now ==="; ps -eo pid,etime,args | grep "bash /mnt/public/hhx/Sim/ops/cluster_worker.sh" | grep -v grep | cut -c1-118
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader
echo "=== done $(date +%H:%M:%S) ==="
