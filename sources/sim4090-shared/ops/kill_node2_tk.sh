#!/bin/bash
# Stop the OLD node2 insert_tubes takeover loop (w_tk_loop -> run_tcurve -> takeover_rollout --server 7202).
# It shares A100 VPP2 6022 with the local production worker -> history contamination.
# kill by PID (patterns live only inside this file, never inline: pkill -f self-matches).
set -uo pipefail
echo "=== before ==="
ps -eo pid,ppid,args | grep -E "w_tk_loop|run_tcurve|takeover_rollout" | grep -v grep
# 1) kill loop parents first so they cannot respawn children
for pat in "w_tk_loop.sh" "run_tcurve.sh"; do
  for pid in $(ps -eo pid,args | grep -F "$pat" | grep -v grep | awk "{print \$1}"); do
    [ "$pid" = "$$" ] && continue
    echo "TERM parent $pid ($pat)"; kill "$pid" 2>/dev/null
  done
done
sleep 3
# 2) kill any remaining rollout workers (python + timeout wrapper)
for pat in "takeover_rollout.py"; do
  for pid in $(ps -eo pid,args | grep -F "$pat" | grep -v grep | awk "{print \$1}"); do
    [ "$pid" = "$$" ] && continue
    echo "TERM worker $pid"; kill "$pid" 2>/dev/null
  done
done
sleep 5
# 3) KILL stragglers
for pat in "w_tk_loop.sh" "run_tcurve.sh" "takeover_rollout.py"; do
  for pid in $(ps -eo pid,args | grep -F "$pat" | grep -v grep | awk "{print \$1}"); do
    [ "$pid" = "$$" ] && continue
    echo "KILL $pid ($pat)"; kill -9 "$pid" 2>/dev/null
  done
done
sleep 1
echo "=== after (expect empty) ==="
ps -eo pid,ppid,args | grep -E "w_tk_loop|run_tcurve|takeover_rollout" | grep -v grep || echo "(clean: no takeover/run_tcurve processes)"
echo "=== remaining project procs ==="
ps -eo pid,etime,args | grep -E "farm_rollout|setup_policy_server|w_farm_retry" | grep -v grep
