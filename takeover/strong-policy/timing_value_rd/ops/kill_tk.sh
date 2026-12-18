#!/bin/bash
# kill_tk.sh -- stop only takeover workers (keep farms alive).
for pat in run_tcurve takeover_rollout w_tk_loop; do
  pkill -9 -f "$pat" 2>/dev/null
done
sleep 2
echo "tk workers stopped"
