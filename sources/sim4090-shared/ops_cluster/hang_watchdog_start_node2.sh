#!/bin/bash
# Start ops/hang_watchdog_unified.sh on node2 (pidfile-guarded, idempotent).
# Unified watchdog follows /proc/<pid>/fd/1 step progress => works for single AND batch mode.
set -uo pipefail
PIDF=/opt/rd_home/hang_watchdog_node2.pid
OUT=/opt/rd_home/logs/hang_watchdog_node2.out
mkdir -p /opt/rd_home/logs
if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF" 2>/dev/null)" 2>/dev/null; then
  echo "hang_watchdog already running pid=$(cat "$PIDF")"; exit 0
fi
setsid nohup bash /mnt/public/hhx/Sim/ops/hang_watchdog_unified.sh 300 > "$OUT" 2>&1 < /dev/null &
echo $! > "$PIDF"; sleep 1
if kill -0 "$(cat "$PIDF")" 2>/dev/null; then echo "hang_watchdog started pid=$(cat "$PIDF")"; else echo "hang_watchdog FAILED"; exit 1; fi
