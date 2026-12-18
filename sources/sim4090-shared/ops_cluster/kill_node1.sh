#!/bin/bash
# Stop all TimingValue-RD Isaac work on node1. Patterns live here, never inline.
set -u
PATTERNS=(
  "w_tk_node1.sh"
  "w_tk_loop.sh"
  "w_tk.sh"
  "cluster_worker.sh"
  "run_tcurve.sh"
  "takeover_rollout.py"
  "farm_rollout.py"
  "catch_cell_node1.sh"
  "ptrace_catcher"
)
for p in "${PATTERNS[@]}"; do pkill -9 -f -- "$p" 2>/dev/null; done
sleep 1
echo "=== remaining ==="
ps -eo pid,args | grep -E "w_tk_node1|cluster_worker|run_tcurve|takeover_rollout|farm_rollout|ptrace_catcher" | grep -v grep || echo "(none)"
