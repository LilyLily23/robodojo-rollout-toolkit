#!/bin/bash
set -uo pipefail
OPS=/mnt/public/hhx/Sim/ops_cluster
for pid in $(ps -eo pid,args | grep -F "ops_cluster/bowls_monitor.sh" | grep -v grep | grep -v "start_bowls_monitor" | awk '{print $1}'); do kill -9 "$pid" 2>/dev/null; done
setsid nohup bash "$OPS/bowls_monitor.sh" > /dev/null 2>&1 < /dev/null &
sleep 2
echo "bowls_monitor pids=$(ps -eo pid,args | grep -F 'ops_cluster/bowls_monitor.sh' | grep -v grep | awk '{print $1}' | tr '\n' ' ')"
