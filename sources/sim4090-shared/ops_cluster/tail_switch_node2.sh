#!/bin/bash
# node2 switch to tail-cell priority (RD_T_FILTER=0.7,0.9) at next cell boundary,
# then 30-min tail-mode trend. Lead 2026-10-29 10:58.
set -uo pipefail
G=/mnt/public/hhx/Sim
GRAY=$G/ops_cluster/gray_batch_node2.sh
LOG=/opt/rd_home/logs/tail_switch.log
TS=/tmp/rd_tail_switch_ts
mkdir -p /opt/rd_home/logs
{
echo "=== tail switch start $(date '+%F %T') ==="
declare -A base
for f in /opt/rd_cell_logs/batch_*.log; do base[$f]=$(grep -ac CELLEND "$f" 2>/dev/null | head -1); done
deadline=$(( $(date +%s) + 720 ))
while [ "$(date +%s)" -lt "$deadline" ]; do
  all=1
  for f in "${!base[@]}"; do cur=$(grep -ac CELLEND "$f" 2>/dev/null | head -1); [ "$cur" -le "${base[$f]}" ] && all=0; done
  [ "$all" = "1" ] && { echo "all 6 workers reached a cell boundary at $(date +%H:%M:%S)"; break; }
  sleep 30
done
echo "--- ends at switch time ---"
for f in /opt/rd_cell_logs/batch_*.log; do echo "$(basename "$f"): ends=$(grep -ac CELLEND "$f" 2>/dev/null | head -1)"; done
echo "--- pause auto_sweep ---"; bash "$GRAY" pause
for tag in it4b sb45 sb67 it4 it6 it57; do bash "$GRAY" batch "$tag"; sleep 3; done
echo "--- resume auto_sweep ---"; bash "$GRAY" resume
sleep 20
echo "--- pending_by_t with t-filter (expect only 0.7/0.9) ---"
for spec in "it4b:insert_tubes:0,1,2,3,4,5,6,7" "sb45:stack_blocks:4,5" "sb67:stack_blocks:6,7" "it4:insert_tubes:4" "it6:insert_tubes:6" "it57:insert_tubes:5,7"; do
  tag=${spec%%:*}; rest=${spec#*:}; task=${rest%%:*}; slots=${rest##*:}
  echo -n "$tag: "
  (cd "$G" && python3 cell_queue.py --task "$task" --data-roots "$G" --out-root "$G" --slots "$slots" --slot-n 8 --t-order "0 0.15 0.3 0.5 0.7 0.9" --cell-order spread --t-filter "0.7,0.9" 2>/dev/null | awk -F"\t" '{print $3}' | sort | uniq -c | tr "\n" " ")
  echo
done
echo "--- child env check ---"
for pid in $(ps -eo pid,args | grep "[t]akeover_rollout.py" | awk '{print $1}'); do echo -n "pid $pid: "; tr "\0" "\n" < /proc/$pid/environ 2>/dev/null | grep -E "^RD_T_FILTER=|^RD_BATCH=|^CUDA_VISIBLE_DEVICES=|^SLOT_LIST=" | tr "\n" " "; echo; done
echo "--- batch pass lines (ours) ---"
for f in tcurve_stack_blocks_s4-5 tcurve_stack_blocks_s6-7 tcurve_insert_tubes_s4 tcurve_insert_tubes_s6 tcurve_insert_tubes_s5-7 tcurve_insert_tubes_s0-1-2-3-4-5-6-7; do l=$(grep -a "BATCH pass=" "$G/logs/$f.log" 2>/dev/null | tail -1); [ -n "$l" ] && echo "$f: $l"; done
date +%s > "$TS"
echo "--- 30-min tail-mode trend start $(date +%H:%M:%S) ---"
T0=$(cat "$TS")
for i in $(seq 1 30); do
  sleep 58
  taildone=$(find "$G/takeover" -name best_of_3.json -newermt "@$T0" 2>/dev/null | grep -cE "/t0\.7/|/t0\.9/")
  alldone=$(find "$G/takeover" -name best_of_3.json -newermt "@$T0" 2>/dev/null | wc -l)
  ends=$(cat /opt/rd_cell_logs/batch_*.log 2>/dev/null | grep -ac CELLEND || echo 0)
  builds=$(cat /opt/rd_cell_logs/batch_*.log 2>/dev/null | grep -ac "env built in" || echo 0)
  reuse=$(cat /opt/rd_cell_logs/batch_*.log 2>/dev/null | grep -ac "cells_done_this_proc=[1-9]" || echo 0)
  oom=$(cat /opt/rd_cell_logs/batch_*.log 2>/dev/null | grep -acE "CUDA out of memory|Out of memory" || echo 0)
  strike=$(grep -a "STRIKE\|POISON" "$G"/logs/tcurve_*.log 2>/dev/null | wc -l)
  crashf=$(find /mnt/public/cwy/robodojo-x1pro/env/lib/python3.11/site-packages/isaacsim/kit/data/Kit/Isaac-Sim/5.1 -name "crash_*.txt" -newermt "@$T0" 2>/dev/null | wc -l)
  g4=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | sed -n 5p)
  echo "$(date +%H:%M:%S) s$i tail_done=$taildone all_done=$alldone ends_tot=$ends builds_tot=$builds reuse=$reuse oom=$oom strike_poison=$strike crashf=$crashf gpu4_free=${g4}"
done
echo "=== tail switch + trend DONE $(date '+%F %T') ==="
} 2>&1 | tee -a "$LOG"
