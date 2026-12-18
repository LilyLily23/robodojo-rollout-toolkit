#!/bin/bash
# Stop ALL node2 project Isaac processes (stuck tk workers + farm worker) to allow a clean restart.
# kill by PID; patterns live only inside this file (never inline pkill -f: it self-matches).
set -uo pipefail
echo "=== before ==="
ps -eo pid,ppid,pcpu,etime,args | grep -E "cluster_worker|run_tcurve|takeover_rollout|w_farm_node2|farm_rollout" | grep -v grep | cut -c1-110
# 1) parents first (loops) so they cannot respawn
for pat in "ops/cluster_worker.sh" "w_farm_node2.sh" "run_tcurve.sh"; do
  for pid in $(ps -eo pid,args | grep -F "$pat" | grep -v grep | awk "{print \$1}"); do
    [ "$pid" = "$$" ] && continue
    echo "TERM parent $pid ($pat)"; kill "$pid" 2>/dev/null
  done
done
sleep 3
# 2) rollout children (python + timeout wrappers)
for pat in "takeover_rollout.py" "farm_rollout.py"; do
  for pid in $(ps -eo pid,args | grep -F "$pat" | grep -v grep | awk "{print \$1}"); do
    [ "$pid" = "$$" ] && continue
    echo "TERM worker $pid ($pat)"; kill "$pid" 2>/dev/null
  done
done
sleep 5
# 3) stragglers
for pat in "ops/cluster_worker.sh" "w_farm_node2.sh" "run_tcurve.sh" "takeover_rollout.py" "farm_rollout.py"; do
  for pid in $(ps -eo pid,args | grep -F "$pat" | grep -v grep | awk "{print \$1}"); do
    [ "$pid" = "$$" ] && continue
    echo "KILL $pid ($pat)"; kill -9 "$pid" 2>/dev/null
  done
done
sleep 1
echo "=== after (expect no Isaac project procs) ==="
ps -eo pid,args | grep -E "cluster_worker|run_tcurve|takeover_rollout|w_farm_node2|farm_rollout" | grep -v grep | cut -c1-110 || true
echo "=== keep-alive procs (must stay) ==="
ps -eo pid,args | grep -E "setup_policy_server|kit_janitor" | grep -v grep | cut -c1-100
