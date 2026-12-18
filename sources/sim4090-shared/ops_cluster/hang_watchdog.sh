#!/bin/bash
# Kill Isaac cells that stop making step progress (cuRobo/CUDA deadlock, Kit error hang)
# WITHOUT touching long-but-progressing failure cells (which must finish 3 attempts).
# Progress signal = last "env0 step: N / M" in the node-local per-cell log.
# usage: hang_watchdog.sh   (env: STALL_SECS default 300)
set -uo pipefail
DIR=/opt/rd_cell_logs
LOG=/opt/rd_home/logs/hang_watchdog.log
STALL_SECS=${STALL_SECS:-300}
mkdir -p /opt/rd_home/logs
declare -A SIG TS
echo "$(date +%H:%M:%S) hang_watchdog start stall=${STALL_SECS}s" >> "$LOG"
while true; do
  now=$(date +%s)
  for f in "$DIR"/*.log; do
    [ -f "$f" ] || continue
    sig="$(stat -c%s "$f" 2>/dev/null):$(tr '\r' '\n' < "$f" 2>/dev/null | grep -aoE 'env0 step: [0-9]+ / [0-9]+' | tail -1)"
    if [ "${SIG[$f]:-}" != "$sig" ]; then SIG[$f]=$sig; TS[$f]=$now; continue; fi
    age=$(( now - ${TS[$f]:-$now} ))
    [ "$age" -lt "$STALL_SECS" ] && continue
    base=$(basename "$f" .log)   # e.g. insert_tubes_s3_s0_l32_t0
    task=${base%%_s[0-9]*}; rest=${base#${task}_s}
    tag=${rest%%_*}; rest=${rest#${tag}_s}
    sel=${rest%%_l*}; rest=${rest#${sel}_l}
    lay=${rest%%_t*}; tt=${rest#${lay}_t}
    pids=$(pgrep -f "takeover_rollout.py --task ${task} --selector ${sel} --layout ${lay} .*--t ${tt} " 2>/dev/null | tr '\n' ' ')
    if [ -n "${pids// /}" ]; then
      echo "$(date +%H:%M:%S) KILL stalled ${age}s cell=${task}/s${sel}/l${lay}/t${tt} pids=[$pids]" >> "$LOG"
      kill -9 $pids 2>/dev/null
    fi
    SIG[$f]="killed:$now"; TS[$f]=$now
  done
  sleep 30
done
