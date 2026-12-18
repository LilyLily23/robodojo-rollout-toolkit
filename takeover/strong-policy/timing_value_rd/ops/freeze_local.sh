#!/bin/bash
# freeze_local.sh -- stop the local desktop takeover workers at a cell boundary so
# the frozen snapshot does not contain half-written cells. Kill patterns live here
# (never on a shell command line) so the caller can never match itself.
set -uo pipefail
L=/media/star/Work/Sim/timing_value_rd
cd "$L" || exit 1
# 1) wait (max 300s) for any in-flight cell to finish: a cell writes best_of_3.json
#    (or dies) -> the batch process advances; we simply wait until no python proc.
for i in $(seq 1 30); do
  n=$(ps -eo args | grep -F "takeover_rollout.py" | grep -v grep | grep -v timeout | wc -l)
  [ "$n" -eq 0 ] && break
  sleep 10
done
# 2) stop wrappers / run_tcurve / python / timeout
for pid in $(ps -eo pid,args | grep -F "w_tk_local.sh" | grep -v grep | awk '{print $1}'); do kill -9 "$pid" 2>/dev/null && echo "stopped wrapper $pid"; done
for pid in $(ps -eo pid,args | grep -F "run_tcurve.sh" | grep -v grep | awk '{print $1}'); do kill -9 "$pid" 2>/dev/null && echo "stopped run_tcurve $pid"; done
for pid in $(ps -eo pid,args | grep -F "takeover_rollout.py" | grep -v grep | awk '{print $1}'); do kill -9 "$pid" 2>/dev/null && echo "stopped python $pid"; done
sleep 2
echo "=== remaining local takeover procs: $(ps -eo args | grep -c '[t]akeover_rollout.py') ==="
echo "=== frozen snapshot ==="
find takeover -name best_of_3.json | wc -l
find takeover -name best_of_3.json -printf '%T@ %p\n' | sort -n > /tmp/rd_freeze_local_snapshot.tsv
wc -l /tmp/rd_freeze_local_snapshot.tsv
