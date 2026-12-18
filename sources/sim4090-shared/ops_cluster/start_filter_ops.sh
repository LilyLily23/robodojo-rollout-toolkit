#!/bin/bash
# idempotent (re)start of filter_ops_node2.sh
set -uo pipefail
OPS=/mnt/public/hhx/Sim/ops_cluster
for pid in $(pgrep -f "filter_ops_node2" 2>/dev/null); do echo "kill old filter_ops $pid"; kill "$pid" 2>/dev/null; done
sleep 2
setsid nohup bash "$OPS/filter_ops_node2.sh" > /dev/null 2>&1 < /dev/null &
sleep 2
echo "filter_ops pids=$(pgrep -f 'filter_ops_node2' | tr '\n' ' ')"
