#!/bin/bash
# Stop node1 workers by PID (process group) + sweep escaped PPID=1 orphans.
set -u
for p in $(pgrep -f "cluster_worker.sh" 2>/dev/null); do
  PG=$(ps -o pgid= -p "$p" 2>/dev/null | tr -d ' ')
  [ -n "$PG" ] && kill -9 -"$PG" 2>/dev/null
done
sleep 2
for p in $(ps -eo pid,ppid,args | awk '/[t]akeover_rollout.py|[r]un_tcurve.sh/ && $2==1 {print $1}'); do
  echo "kill escaped orphan pid=$p"; kill -9 "$p" 2>/dev/null
done
sleep 1
echo "=== remaining ==="
pgrep -af "cluster_worker.sh|run_tcurve.sh|takeover_rollout.py" | grep -v grep || echo "(none)"
