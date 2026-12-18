#!/bin/bash
# Stabilize GPU3: kill it57 (double-worker memory pressure caused watchdog stalls/poison); keep it4b (0-7 sweep, full it coverage).
set -uo pipefail
OPS=/mnt/public/hhx/Sim/ops_cluster
L=/opt/rd_home/logs
LOG=$L/fix_gpu3_double.log
exec >> "$LOG" 2>&1
echo "=== fix_gpu3_double $(date +%F_%T) ==="
kill_tree(){ local r=$1 c; for c in $(ps -eo pid,ppid | awk -v r="$r" '$2==r{print $1}'); do kill_tree "$c"; done; kill -9 "$r" 2>/dev/null; }
for pid in $(ps -eo pid,args | grep -F "cluster_worker.sh" | grep -F "insert_tubes 7235 5,7" | grep -v grep | awk '{print $1}'); do echo "kill it57 $pid"; kill_tree "$pid"; done
sleep 4
echo "workers now:"; ps -eo pid,etime,args | grep "bash /mnt/public/hhx/Sim/ops/cluster_worker.sh" | grep -v grep | cut -c1-118
echo "=== GPU3 ==="; nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader | sed -n 4p
echo "=== poison cells inventory ==="; find /mnt/public/hhx/Sim/takeover -name ".poison" 2>/dev/null | head -20
echo "=== done $(date +%H:%M:%S) ==="
