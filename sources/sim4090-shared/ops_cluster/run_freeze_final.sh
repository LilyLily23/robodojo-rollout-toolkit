#!/bin/bash
set -uo pipefail
L=/opt/rd_home/logs
exec >> "$L/run_freeze_final.log" 2>&1
echo "=== run_freeze_final $(date +%F_%T) ==="
for pid in $(pgrep -f "sb_to_it_node2.sh" 2>/dev/null); do echo "kill sb_to_it $pid"; kill "$pid" 2>/dev/null; done
for pid in $(pgrep -f "hang_watchdog_unified" 2>/dev/null); do echo "kill hang_watchdog $pid"; kill "$pid" 2>/dev/null; done
sleep 3
bash /mnt/public/hhx/Sim/ops_cluster/freeze_node2.sh --apply
echo "=== freeze rc=$? ==="
bash /mnt/public/hhx/Sim/ops_cluster/node2_final_report.sh
echo "=== run_freeze_final DONE $(date +%H:%M:%S) ==="
