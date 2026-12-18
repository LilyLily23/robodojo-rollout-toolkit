#!/bin/bash
# Start kit_janitor once per node (pidfile-guarded). Safe to re-run.
PIDF=/opt/rd_home/kit_janitor.pid
mkdir -p /opt/rd_home/logs
if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF" 2>/dev/null)" 2>/dev/null; then
  echo "janitor already running pid=$(cat "$PIDF")"; exit 0
fi
setsid nohup bash /mnt/public/hhx/Sim/ops_cluster/kit_janitor.sh >/dev/null 2>&1 </dev/null &
echo $! > "$PIDF"
sleep 1
if kill -0 "$(cat "$PIDF")" 2>/dev/null; then echo "janitor started pid=$(cat "$PIDF")"; else echo "janitor FAILED to start"; exit 1; fi
