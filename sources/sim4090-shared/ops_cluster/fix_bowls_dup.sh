#!/bin/bash
# Clean duplicate stack_bowls_random workers (old roots from wrong quoting kill) + old smoke; keep new roots.
set -uo pipefail
kill_subtree(){ local r=$1; local c; for c in $(ps -eo pid,ppid | awk -v r="$r" '$2==r{print $1}'); do kill_subtree "$c"; done; kill -9 "$r" 2>/dev/null; }
for root in 1195035 1195036; do
  if [ -d "/proc/$root" ]; then kill_subtree "$root"; echo "killed old root $root"; fi
done
for port in 7218 7222; do
  for pid in $(ps -eo pid,args | grep -F "cluster_worker.sh" | grep -F "stack_bowls_random $port" | grep -v grep | awk '{print $1}'); do
    case "$pid" in 1197796|1197797) continue;; esac
    kill_subtree "$pid"; echo "killed dup worker $pid port=$port"
  done
done
for pid in $(ps -eo pid,args | grep -F "smoke_bowls.sh" | grep -v grep | awk '{print $1}'); do
  kill_subtree "$pid"; echo "killed smoke wrapper $pid"
done
for pid in $(ps -eo pid,args | grep -F "takeover_rollout.py --task stack_bowls_random" | grep -v grep | awk '{print $1}'); do
  if tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -q "RD_CLUSTER_HOME=/opt/rd_home/w_smoke_bowls"; then kill -9 "$pid"; echo "killed smoke py $pid"; fi
done
sleep 3
echo "=== after cleanup: cluster_workers ==="
ps -eo pid,etime,args | grep "bash /mnt/public/hhx/Sim/ops/cluster_worker.sh" | grep -v grep | cut -c1-115
echo "=== clients per port ==="
for port in 7218 7222; do echo -n "port $port: "; ps -eo pid,args | grep "[t]akeover_rollout.py" | grep -c -- "--server $port"; done
echo "=== remove kernel-stale claims for bowls cells ==="
find /mnt/public/hhx/Sim/takeover/stack_bowls_random -name ".claim" 2>/dev/null | head -10
