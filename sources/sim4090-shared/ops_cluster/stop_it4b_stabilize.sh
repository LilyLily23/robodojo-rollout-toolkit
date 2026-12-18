#!/bin/bash
# Stop overlapping all-8 worker (it4b) to eliminate claim-contention false strikes; keep 4 disjoint workers;
# clear poison+strike counters.
set -uo pipefail
G=/mnt/public/hhx/Sim
L=/opt/rd_home/logs
LOG=$L/stop_it4b_stabilize.log
exec >> "$LOG" 2>&1
echo "=== stop_it4b_stabilize $(date +%F_%T) ==="
kill_tree(){ local r=$1 c; for c in $(ps -eo pid,ppid | awk -v r="$r" '$2==r{print $1}'); do kill_tree "$c"; done; kill -9 "$r" 2>/dev/null; }
for pid in $(ps -eo pid,args | grep -F "cluster_worker.sh" | grep -F "insert_tubes 7233 0,1,2,3,4,5,6,7" | grep -v grep | awk '{print $1}'); do echo "stop it4b $pid"; kill_tree "$pid"; done
sleep 4
echo "workers now:"; ps -eo pid,etime,args | grep "bash /mnt/public/hhx/Sim/ops/cluster_worker.sh" | grep -v grep | cut -c1-115
echo "--- clear poison + strike counters ---"
find "$G/takeover" -name ".poison" -delete 2>/dev/null
rm -f /tmp/rd_strike_* 2>/dev/null
echo "poison_left=$(find "$G/takeover" -name '.poison' 2>/dev/null | wc -l) strikes=$(ls /tmp/rd_strike_* 2>/dev/null | wc -l)"
echo "=== done $(date +%H:%M:%S) ==="
