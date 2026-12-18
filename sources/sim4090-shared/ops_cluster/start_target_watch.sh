#!/bin/bash
# idempotent launcher for target_watch_node2.sh (pattern stays inside this file only)
set -uo pipefail
OPS=/mnt/public/hhx/Sim/ops_cluster
if pgrep -f "target_watch_node2" >/dev/null 2>&1; then echo "target_watch already running pids=$(pgrep -f target_watch_node2 | tr '\n' ' ')"; exit 0; fi
setsid nohup bash "$OPS/target_watch_node2.sh" > /dev/null 2>&1 < /dev/null &
sleep 2
echo "target_watch started pids=$(pgrep -f target_watch_node2 | tr '\n' ' ') log=/opt/rd_home/logs/target_status.log"
