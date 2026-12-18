#!/bin/bash
# 08:30: stop accepting new cells on node2: kill cluster_worker loops + run_tcurve; leave in-flight batch python to finish current pass.
set -uo pipefail
OPS=/mnt/public/hhx/Sim/ops_cluster
L=/opt/rd_home/logs
LOG=$L/stop_accept_0830.log
exec >> "$LOG" 2>&1
echo "=== stop_accept $(date +%F_%T) ==="
kill_tree(){ local r=$1 c; for c in $(ps -eo pid,ppid | awk -v r="$r" '$2==r{print $1}'); do kill_tree "$c"; done; kill -TERM "$r" 2>/dev/null; sleep 1; kill -9 "$r" 2>/dev/null; }
# kill wrapper loops (prevents restarts)
for pid in $(ps -eo pid,args | grep -F "ops/cluster_worker.sh" | grep -v grep | awk '{print $1}'); do echo "stop cluster_worker $pid"; kill_tree "$pid"; done
# kill run_tcurve pass orchestrators (prevents new passes)
for pid in $(ps -eo pid,args | grep -F "run_tcurve.sh" | grep -v grep | awk '{print $1}'); do echo "stop run_tcurve $pid"; kill_tree "$pid"; done
sleep 3
echo "workers_left=$(ps -eo args | grep -F 'ops/cluster_worker.sh' | grep -v grep | wc -l)"
echo "run_tcurve_left=$(ps -eo args | grep -F 'run_tcurve.sh' | grep -v grep | wc -l)"
echo "batch_py_left=$(ps -eo args | grep -c '[t]akeover_rollout.py')"
echo "=== done $(date +%H:%M:%S) ==="
