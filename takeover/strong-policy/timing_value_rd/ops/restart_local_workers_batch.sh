#!/bin/bash
# restart_local_workers_batch.sh -- restart the local desktop takeover workers in
# batch mode (RD_BATCH=4: one Isaac process per 4 cells, env reused).
# Kill patterns live in this file (not on a shell command line) so the caller can
# never match them; PPID=1 orphans of killed wrappers are cleaned explicitly.
set -uo pipefail
L=/media/star/Work/Sim/timing_value_rd
cd "$L" || exit 1

# 1) stop existing local workers + their python/timeouts
for pid in $(ps -eo pid,args | grep -F "w_tk_local.sh" | grep -v "grep" | awk '{print $1}'); do
  kill -9 "$pid" 2>/dev/null && echo "stopped wrapper $pid"
done
for pid in $(ps -eo pid,args | grep -F "run_tcurve.sh" | grep -v "grep" | awk '{print $1}'); do
  kill -9 "$pid" 2>/dev/null && echo "stopped run_tcurve $pid"
done
for pid in $(ps -eo pid,args | grep -F "takeover_rollout.py" | grep -v "grep" | awk '{print $1}'); do
  kill -9 "$pid" 2>/dev/null && echo "stopped python $pid"
done
for pid in $(ps -eo pid,args | grep -F "timeout" | grep -F "takeover_rollout" | grep -v "grep" | awk '{print $1}'); do
  kill -9 "$pid" 2>/dev/null && echo "stopped timeout $pid"
done
sleep 3
# 2) relaunch: 3 workers, all sweep (0-7), done-roots = cluster read-only mirror
M="$L/audit/cluster_mirror"
# per-task T filter: insert_tubes t0.5 is the S4 action-budget binding arm (few
# successful cells), stack_blocks only needs the 0.7/0.9 tail.
setsid nohup env SLOT_LIST="0,1,2,3,4,5,6,7" RD_DONE_ROOTS="$M" RD_BATCH=4 \
  bash "$L/ops/w_tk_local.sh" insert_tubes 7102 0 8 > "$L/logs/line_tk_it_batch.log" 2>&1 < /dev/null &
setsid nohup env SLOT_LIST="0,1,2,3,4,5,6,7" RD_DONE_ROOTS="$M" RD_BATCH=4 \
  bash "$L/ops/w_tk_local.sh" stack_blocks 7101 0 8 > "$L/logs/line_tk_sb_batch.log" 2>&1 < /dev/null &
setsid nohup env SLOT_LIST="0,1,2,3,4,5,6,7" RD_DONE_ROOTS="$M" RD_BATCH=4 \
  bash "$L/ops/w_tk_local.sh" insert_tubes 7104 0 8 > "$L/logs/line_tk_it4_batch.log" 2>&1 < /dev/null &
sleep 3
echo "=== launched ==="
ps -eo pid,args | grep -F "w_tk_local.sh" | grep -v "grep" | head -4
