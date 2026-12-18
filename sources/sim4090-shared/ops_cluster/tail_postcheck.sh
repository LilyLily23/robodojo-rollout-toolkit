#!/bin/bash
# Post tail-switch check: run after switch verification finished on node2.
set -uo pipefail
G=/mnt/public/hhx/Sim
echo "=== POST TAIL-SWITCH CHECK $(date '+%F %T') ==="
echo "--- tail_switch log (from 2nd start) ---"
awk '/=== tail switch start 2026-10-29 10:49:46/{p=1} p' /opt/rd_home/logs/tail_switch.log | head -80
echo "--- workers / RD_T_FILTER ---"
ps -eo pid,etime,args | grep -E "ops/cluster_worker" | grep -v grep | cut -c1-120
for pid in $(ps -eo pid,args | grep "[t]akeover_rollout.py" | awk '{print $1}'); do echo -n "pid $pid: "; tr "\0" "\n" < /proc/$pid/environ 2>/dev/null | grep -E "^RD_T_FILTER=|^RD_BATCH=|^CUDA_VISIBLE_DEVICES=|^SLOT_LIST=" | tr "\n" " "; echo; done
echo "--- pending_by_t per worker (filter 0.7,0.9) ---"
for spec in "it4b:insert_tubes:0,1,2,3,4,5,6,7" "sb45:stack_blocks:4,5" "sb67:stack_blocks:6,7" "it4:insert_tubes:4" "it6:insert_tubes:6" "it57:insert_tubes:5,7"; do
  tag=${spec%%:*}; rest=${spec#*:}; task=${rest%%:*}; slots=${rest##*:}
  echo -n "$tag: "
  (cd "$G" && python3 cell_queue.py --task "$task" --data-roots "$G" --out-root "$G" --slots "$slots" --slot-n 8 --t-order "0 0.15 0.3 0.5 0.7 0.9" --cell-order spread --t-filter "0.7,0.9" 2>/dev/null | awk -F"\t" '{print $3}' | sort | uniq -c | tr "\n" " ")
  echo
done
echo "--- BATCH pass lines (ours) ---"
for f in tcurve_stack_blocks_s4-5 tcurve_stack_blocks_s6-7 tcurve_insert_tubes_s4 tcurve_insert_tubes_s6 tcurve_insert_tubes_s5-7 tcurve_insert_tubes_s0-1-2-3-4-5-6-7; do l=$(grep -a "BATCH pass=" "$G/logs/$f.log" 2>/dev/null | tail -1); [ -n "$l" ] && echo "$f: $l"; done
echo "--- faults ---"
echo "strike_poison=$(grep -a 'STRIKE\|POISON' $G/logs/tcurve_*.log 2>/dev/null | wc -l) oom=$(cat /opt/rd_cell_logs/batch_*.log 2>/dev/null | grep -acE 'CUDA out of memory|Out of memory') crash_since_1048=$(find /mnt/public/cwy/robodojo-x1pro/env/lib/python3.11/site-packages/isaacsim/kit/data/Kit/Isaac-Sim/5.1 -name 'crash_*.txt' -newermt '10:48' 2>/dev/null | wc -l)"
echo "--- 11:02 batch summary file (if ready) ---"
ls -la /opt/rd_home/logs/batch_30min_summary.txt 2>/dev/null && head -60 /opt/rd_home/logs/batch_30min_summary.txt
echo "--- tail mode trend so far ---"
grep -aE "tail_done=|trend start" /opt/rd_home/logs/tail_switch.log | tail -8
