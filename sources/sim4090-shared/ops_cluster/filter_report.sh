#!/bin/bash
# node2 filter-mode report: pending per T, success, last-30min completions, faults, reuse, conversion.
set -uo pipefail
G=/mnt/public/hhx/Sim
LOG=/opt/rd_home/logs/filter_report.log
{
echo "=== node2 filter report $(date '+%F %T') ==="
echo "--- workers / filters ---"
ps -eo pid,etime,args | grep "ops/cluster_worker" | grep -v grep | cut -c1-115
for pid in $(ps -eo pid,args | grep "[t]akeover_rollout.py" | awk '{print $1}'); do echo -n "pid $pid: "; tr "\0" "\n" < /proc/$pid/environ 2>/dev/null | grep -E "^RD_T_FILTER=|^CUDA_VISIBLE_DEVICES=|^SLOT_LIST=" | tr "\n" " "; echo; done
echo "--- pending per worker (with its filter) ---"
for spec in "sb45:stack_blocks:4,5:0.7,0.9" "sb67:stack_blocks:6,7:0.7,0.9" "it4:insert_tubes:4:0.5,0.7,0.9" "it6:insert_tubes:6:0.5,0.7,0.9" "it57:insert_tubes:5,7:0.5,0.7,0.9" "it4b_insert_tubes:insert_tubes:0,1,2,3,4,5,6,7:0.5,0.7,0.9"; do
  tag=${spec%%:*}; rest=${spec#*:}; task=${rest%%:*}; rest2=${rest#*:}; slots=${rest2%%:*}; filt=${rest2##*:}
  echo -n "$tag: "
  (cd "$G" && python3 cell_queue.py --task "$task" --data-roots "$G" --out-root "$G" --slots "$slots" --slot-n 8 --t-order "0 0.15 0.3 0.5 0.7 0.9" --cell-order spread --t-filter "$filt" 2>/dev/null | awk -F"\t" '{print $3}' | sort | uniq -c | tr "\n" " ")
  echo
done
echo "--- IT unique pending (all slots, 0.5/0.7/0.9) + SB unique (0.7/0.9) ---"
(cd "$G" && python3 cell_queue.py --task insert_tubes --data-roots "$G" --out-root "$G" --slots 0,1,2,3,4,5,6,7 --slot-n 8 --t-order "0 0.15 0.3 0.5 0.7 0.9" --cell-order spread --t-filter "0.5,0.7,0.9" 2>/dev/null | awk -F"\t" '{print $3}' | sort | uniq -c | tr "\n" " "); echo " (it)"
(cd "$G" && python3 cell_queue.py --task stack_blocks --data-roots "$G" --out-root "$G" --slots 0,1,2,3,4,5,6,7 --slot-n 8 --t-order "0 0.15 0.3 0.5 0.7 0.9" --cell-order spread --t-filter "0.7,0.9" 2>/dev/null | awk -F"\t" '{print $3}' | sort | uniq -c | tr "\n" " "); echo " (sb)"
echo "--- success counts (done:success) ---"
cnt(){ local tot=0 suc=0 f s; for f in "$G"/takeover/$1/selector*/layout*/t$2/best_of_3.json; do [ -f "$f" ] || continue; tot=$((tot+1)); s=$(python3 -c "import json,sys;print(1 if json.load(open(sys.argv[1])).get('success') else 0)" "$f" 2>/dev/null || echo 0); suc=$((suc+s)); done; echo "$tot:$suc"; }
echo "it0.5=$(cnt insert_tubes 0.5) it0.7=$(cnt insert_tubes 0.7) it0.9=$(cnt insert_tubes 0.9) sb0.9=$(cnt stack_blocks 0.9) sb0.7=$(cnt stack_blocks 0.7)"
echo "--- completions last 30 min by T ---"
for spec in "insert_tubes 0.5" "insert_tubes 0.7" "insert_tubes 0.9" "stack_blocks 0.7" "stack_blocks 0.9"; do set -- $spec; n=$(find "$G/takeover/$1" -name best_of_3.json -newermt '-30 minutes' -path "*/t$2/*" 2>/dev/null | wc -l); echo -n "$1 t$2=$n "; done; echo
echo "--- attempts distribution for last-30min cells ---"
for f in $(find "$G/takeover" -name best_of_3.json -newermt '-30 minutes' 2>/dev/null); do python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print('attempts=%s success=%s'%(d.get('attempts'),d.get('success')))" "$f" 2>/dev/null; done | sort | uniq -c
echo "--- faults ---"
echo "strike_poison_ours=$(grep -a 'STRIKE\|POISON' $G/logs/tcurve_stack_blocks_s4-5.log $G/logs/tcurve_stack_blocks_s6-7.log $G/logs/tcurve_insert_tubes_s4.log $G/logs/tcurve_insert_tubes_s6.log $G/logs/tcurve_insert_tubes_s5-7.log 2>/dev/null | wc -l) oom=$(cat /opt/rd_cell_logs/batch_*.log 2>/dev/null | grep -acE 'CUDA out of memory|Out of memory') crash_today=$(find /mnt/public/cwy/robodojo-x1pro/env/lib/python3.11/site-packages/isaacsim/kit/data/Kit/Isaac-Sim/5.1 -name 'crash_*.txt' -newermt '10:13' 2>/dev/null | wc -l)"
echo "poison_files=$(find $G/takeover -name '.poison' -newermt '10:13' 2>/dev/null | wc -l)"
echo "--- env reuse ---"
echo "reuse_events=$(cat /opt/rd_cell_logs/batch_*.log 2>/dev/null | grep -ac 'cells_done_this_proc=[1-9]') builds=$(cat /opt/rd_cell_logs/batch_*.log 2>/dev/null | grep -ac 'env built in')"
echo "--- conversion markers / daemons ---"
ls /opt/rd_home/conv_node2_* 2>/dev/null || echo "(no sb->it conversion yet)"
pgrep -af "filter_ops_node2|target_watch_node2" | cut -c1-80
echo "--- GPU ---"; nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader
echo "--- target status log tail ---"; tail -3 /opt/rd_home/logs/target_status.log
} 2>&1 | tee -a "$LOG"
