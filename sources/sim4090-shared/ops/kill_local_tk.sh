#!/bin/bash
# kill_local_tk.sh -- stop local takeover workers only (farm + monitor + tunnels untouched).
# Patterns live in this file so the caller's own command line can never match.
set -uo pipefail
for pat in w_tk_local run_tcurve takeover_rollout; do
  pkill -9 -f "$pat" 2>/dev/null
done
sleep 2
echo "remaining tk procs:"
ps -eo pid,args | awk '/run_tcurve|takeover_rollout|w_tk_local/ && !/awk/ {print}'
