#!/bin/bash
# Restart the tail-switch helper cleanly (kill old instances by exact script-path match, then launch).
set -uo pipefail
OPS=/mnt/public/hhx/Sim/ops_cluster
# kill old instances (pattern lives in this file only)
for pid in $(pgrep -f "[/]mnt/public/hhx/Sim/ops_cluster/tail_switch_node2.sh" 2>/dev/null); do
  echo "kill old tail_switch pid=$pid"; kill "$pid" 2>/dev/null
done
sleep 2
setsid nohup bash "$OPS/tail_switch_node2.sh" > "$OPS/../logs/tail_switch.out" 2>&1 < /dev/null &
sleep 2
new=$(pgrep -f "[/]mnt/public/hhx/Sim/ops_cluster/tail_switch_node2.sh" | tr '\n' ' ')
echo "new tail_switch pids=$new"
if [ -z "$new" ]; then echo "LAUNCH FAILED"; exit 1; fi
