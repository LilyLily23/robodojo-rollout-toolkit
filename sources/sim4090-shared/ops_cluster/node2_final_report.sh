#!/bin/bash
# node2 final report: done/success by task/T, poison/strike, incomplete cells list; writes /opt/rd_home/logs/node2_final_report.txt
set -uo pipefail
G=/mnt/public/hhx/Sim
L=/opt/rd_home/logs
OUT=$L/node2_final_report.txt
{
echo "=== NODE2 FINAL REPORT $(date +%F_%T) ==="
echo "--- process state ---"
echo "workers=$(ps -eo args | grep -F 'ops/cluster_worker.sh' | grep -v grep | wc -l) batch_py=$(ps -eo args | grep -c '[t]akeover_rollout.py') run_tcurve=$(ps -eo args | grep -F 'run_tcurve.sh' | grep -v grep | wc -l)"
echo "--- total done (best_of_3 in shared tree) ---"
find "$G/takeover" -name best_of_3.json 2>/dev/null | wc -l
echo "--- per task/T done/success ---"
for t in insert_tubes stack_blocks; do for tt in 0 0.15 0.3 0.5 0.7 0.9; do
  tot=0; suc=0
  for f in "$G"/takeover/$t/selector*/layout*/t$tt/best_of_3.json; do
    [ -f "$f" ] || continue; tot=$((tot+1))
    s=$(python3 -c "import json,sys;print(1 if json.load(open(sys.argv[1])).get('success') else 0)" "$f" 2>/dev/null || echo 0); suc=$((suc+s))
  done
  [ "$tot" != "0" ] && echo "$t t$tt done=$tot success=$suc"
done; done
echo "--- poison / strike ---"
echo "poison_files=$(find "$G/takeover" -name '.poison' 2>/dev/null | wc -l)"
find "$G/takeover" -name '.poison' 2>/dev/null
echo "strike_counters=$(ls /tmp/rd_strike_* 2>/dev/null | wc -l)"
echo "--- incomplete cells (no best_of_3, pending union, per task/T) ---"
cd "$G"
for t in insert_tubes stack_blocks; do
  python3 cell_queue.py --task "$t" --data-roots "$G" --out-root "$G" --slots 0,1,2,3,4,5,6,7 --slot-n 8 --t-order "0 0.15 0.3 0.5 0.7 0.9" --cell-order spread 2>/dev/null | awk -F"\t" -v T="$t" '{print T"/s"$1"/l"$2"/t"$3}'
done
echo "--- incomplete count by task/T ---"
for t in insert_tubes stack_blocks; do for tt in 0 0.15 0.3 0.5 0.7 0.9; do
  n=$(cd "$G" && python3 cell_queue.py --task "$t" --data-roots "$G" --out-root "$G" --slots 0,1,2,3,4,5,6,7 --slot-n 8 --t-order "0 0.15 0.3 0.5 0.7 0.9" --cell-order spread 2>/dev/null | awk -F"\t" -v T="$t" -v TT="$tt" '$3==TT{print}' | wc -l)
  echo "$t t$tt pending=$n"
done; done
echo "--- claim/in-flight leftovers ---"
find "$G/takeover" -name ".claim" 2>/dev/null | head -20
} > "$OUT" 2>&1
echo "written $OUT"
