#!/bin/bash
# kill_all.sh -- stop all pipeline processes on this host (patterns live in the
# file, not in the caller's command line, so the caller never matches itself).
for pat in run_tcurve takeover_rollout farm_rollout farm_retry w_cells w_tk_loop; do
  pkill -9 -f "$pat" 2>/dev/null
done
sleep 2
ps -eo args | grep -cE "takeover_rollout|farm_rollout|run_tcurve" || true
