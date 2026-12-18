#!/bin/bash
# Restart 4 workers fresh after batch SIGSEGV cluster (Kit long-run crash); purge kit state; clear strikes.
set -uo pipefail
OPS=/mnt/public/hhx/Sim/ops_cluster
L=/opt/rd_home/logs
LOG=$L/restart_grid4_fresh.log
exec >> "$LOG" 2>&1
echo "=== restart_grid4_fresh $(date +%F_%T) ==="
kill_tree(){ local r=$1 c; for c in $(ps -eo pid,ppid | awk -v r="$r" '$2==r{print $1}'); do kill_tree "$c"; done; kill -9 "$r" 2>/dev/null; }
for pid in $(ps -eo pid,args | grep -F "ops/cluster_worker.sh" | grep -v grep | awk '{print $1}'); do echo "stop worker $pid"; kill_tree "$pid"; done
sleep 5
for pid in $(ps -eo pid,args | grep -E "run_tcurve|takeover_rollout" | grep -v grep | awk '{print $1}'); do kill -9 "$pid" 2>/dev/null; done
sleep 2
rm -f /tmp/rd_strike_* 2>/dev/null
find /mnt/public/hhx/Sim/takeover -name ".poison" -delete 2>/dev/null
bash "$OPS/purge_kit_state.sh"
start(){ local gpu=$1 port=$2 slots=$3
  setsid nohup env RD_BATCH=4 RD_OBS_SHRINK=2 bash "$OPS/w_tk_node2.sh" "$gpu" insert_tubes "$port" "$slots" 8 > "$L/w_tk_g${gpu}_p${port}_s$(echo $slots | tr ',' '-').log" 2>&1 < /dev/null &
  echo "started gpu=$gpu port=$port slots=$slots"
}
start 6 7231 "0,1"
start 7 7233 "2,3"
start 5 7231 "5,7"
start 4 7236 "4,6"
sleep 25
echo "=== workers ==="; ps -eo pid,etime,args | grep "bash /mnt/public/hhx/Sim/ops/cluster_worker.sh" | grep -v grep | cut -c1-115
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader
echo "=== done $(date +%H:%M:%S) ==="
