#!/bin/bash
# kill_local_all.sh -- stop every TimingValue pipeline process on this desktop.
# The patterns live in this file (never on the caller's command line), so the
# pkill never matches the calling shell (the historic "pkill suicide" bug).
set -uo pipefail
for pat in run_tcurve takeover_rollout farm_rollout farm_retry w_tk_local \
           monitor.sh tunnel_supervisor tunnels_local; do
  pkill -9 -f "$pat" 2>/dev/null
done
# the old shared-forward ssh (5x -L in one process) and any tunnels_local ssh
pkill -9 -f "ssh -N -p 41275 .*7101:localhost:6021" 2>/dev/null
sleep 2
echo "remaining pipeline procs:"
ps -eo pid,args | grep -E "run_tcurve|takeover_rollout|farm_rollout|farm_retry|tunnel_supervisor" | grep -v grep || true
echo "done"
