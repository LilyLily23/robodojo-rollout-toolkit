#!/bin/bash
# hang_watchdog.sh -- kill stuck takeover cells (works for single-cell AND batch
# mode, i.e. processes started with --cells-file).
#
# Symptom (observed on both cluster nodes and the local desktop): a cell can
# hang inside cuRobo IK (`solve_ik_to_joint`) when the GPU is shared/contended.
# faulthandler keeps printing dumps but the step counter never advances and the
# cell would otherwise burn its whole timeout.
#
# Detection: every takeover_rollout.py process writes [env0 step: N] lines to
# its stdout, which run_tcurve.sh redirects to a log file. We follow
# /proc/<pid>/fd/1 to that file (works for both modes; batch processes have no
# --layout/--t on the cmdline anymore) and kill the process if the last step
# number has not advanced for STALL seconds. A process that produced no step
# line at all and whose log has been silent for 2*STALL is killed as well
# (stuck in env build / lost WS).
#
# Legitimately long FAILURE cells keep advancing steps, so they are never
# killed. Killing a batch process only loses its current cell: completed cells
# already have best_of_3.json, the claim of the dead pid is reclaimed and the
# leftover attempt files are cleaned by the next process (same rule as before).
#
# Usage: hang_watchdog.sh [stall_seconds]   (default 300)
set -uo pipefail
STALL=${1:-300}
STATE=/tmp/rd_hang_watchdog
mkdir -p "$STATE"
LOG=/tmp/rd_hang_watchdog.log

for f in /tmp/rd_hang_watchdog_*.log; do :; done
last_step() {  # logfile -> last step number (empty if none)
  tr '\r' '\n' < "$1" 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' \
    | grep -aoE 'env0 step: [0-9]+' | tail -1 | grep -oE '[0-9]+$'
}

while true; do
  NOW=$(date +%s)
  for pid in $(ps -eo pid,args | grep -E '[t]akeover_rollout\.py' | grep -v timeout | awk '{print $1}'); do
    logf=$(readlink "/proc/$pid/fd/1" 2>/dev/null || true)
    [ -z "$logf" ] && continue
    [ -f "$logf" ] || continue
    step=$(last_step "$logf")
    sf="$STATE/${pid}.state"
    if [ -z "${step:-}" ]; then
      # no step line yet: only guard against a totally silent/stuck process
      lm=$(stat -c %Y "$logf" 2>/dev/null || echo 0)
      if [ $(( NOW - lm )) -ge $(( STALL * 2 )) ]; then
        echo "$(date +%H:%M:%S) HANG(no-output) pid=$pid log=$logf silent=$((NOW-lm))s -> kill" >> "$LOG"
        kill -9 "$pid" 2>/dev/null
      fi
      continue
    fi
    prev=$(cat "$sf" 2>/dev/null | cut -d' ' -f1)
    prevt=$(cat "$sf" 2>/dev/null | cut -d' ' -f2)
    if [ "${prev:-}" = "$step" ] && [ -n "${prevt:-}" ] && [ $(( NOW - prevt )) -ge "$STALL" ]; then
      echo "$(date +%H:%M:%S) HANG pid=$pid step=$step stalled=$((NOW-prevt))s log=$logf -> kill" >> "$LOG"
      kill -9 "$pid" 2>/dev/null
      rm -f "$sf"
      continue
    fi
    if [ "${prev:-}" != "$step" ] || [ -z "${prevt:-}" ]; then
      echo "$step $NOW" > "$sf"
    else
      echo "$step $prevt" > "$sf"
    fi
  done
  # prune state files of dead pids (avoid unbounded growth after restarts)
  for f in "$STATE"/*.state; do
    [ -e "$f" ] || continue
    p=$(basename "$f" .state)
    kill -0 "$p" 2>/dev/null || rm -f "$f"
  done
  sleep 30
done
