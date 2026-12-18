#!/bin/bash
# FINAL STOP (Lead: stop everything now): kill supp procs + residual workers/daemons; write final snapshot.
set -uo pipefail
G=/mnt/public/hhx/Sim
L=/opt/rd_home/logs
OUT=$L/node2_final_snapshot.txt
LOG=$L/final_stop.log
exec >> "$LOG" 2>&1
echo "=== final_stop $(date +%F_%T) ==="
# kill supp procs and timeouts
for pid in $(pgrep -f "takeover_rollout.py --task insert_tubes --L 500" 2>/dev/null); do echo "kill supp $pid"; kill -9 "$pid" 2>/dev/null; done
for pid in $(pgrep -f "timeout 5400" 2>/dev/null); do kill -9 "$pid" 2>/dev/null; done
# kill any residual workers / daemons (keep Pi_05 + kit_janitor)
for pid in $(ps -eo pid,args | grep -E "ops/cluster_worker.sh|run_tcurve.sh|sb_to_it_node2|hang_watchdog_unified|auto_sweep_node2|filter_ops_node2|target_watch_node2|tail_switch_node2" | grep -v grep | awk '{print $1}'); do echo "kill residual $pid"; kill -9 "$pid" 2>/dev/null; done
sleep 3
{
echo "=== NODE2 FINAL SNAPSHOT $(date +%F_%T) ==="
echo "--- process state ---"
echo "workers=$(ps -eo args | grep -F 'ops/cluster_worker.sh' | grep -v grep | wc -l)"
echo "run_tcurve=$(ps -eo args | grep -F 'run_tcurve.sh' | grep -v grep | wc -l)"
echo "takeover_py=$(ps -eo args | grep -c '[t]akeover_rollout.py')"
echo "pi05_6011=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:6011/)"
echo "kit_janitor=$(ps -eo args | grep -c '[k]it_janitor')"
echo "--- shared done (best_of_3) ---"
find "$G/takeover" -name best_of_3.json 2>/dev/null | wc -l
echo "--- done by task/T ---"
for t in insert_tubes stack_blocks; do for tt in 0 0.15 0.3 0.5 0.7 0.9; do
  tot=$(find "$G/takeover/$t" -path "*/t$tt/best_of_3.json" 2>/dev/null | wc -l)
  suc=0
  for f in "$G"/takeover/$t/selector*/layout*/t$tt/best_of_3.json; do [ -f "$f" ] || continue; s=$(python3 -c "import json,sys;print(1 if json.load(open(sys.argv[1])).get('success') else 0)" "$f" 2>/dev/null||echo 0); suc=$((suc+s)); done
  [ "$tot" != "0" ] && echo "$t t$tt done=$tot success=$suc"
done; done
echo "--- poison/strike ---"
echo "poison=$(find "$G/takeover" -name '.poison' 2>/dev/null | wc -l) strike_files=$(ls /tmp/rd_strike_* 2>/dev/null | wc -l)"
echo "--- remaining incomplete cells (union pending) ---"
cd "$G"
for t in insert_tubes stack_blocks; do
  python3 cell_queue.py --task "$t" --data-roots "$G" --out-root "$G" --slots 0,1,2,3,4,5,6,7 --slot-n 8 --t-order "0 0.15 0.3 0.5 0.7 0.9" --cell-order spread 2>/dev/null | awk -F"\t" -v T="$t" '{print T"/s"$1"/l"$2"/t"$3}'
done
echo "--- incomplete count ---"
echo "it_pending=$(cd "$G" && python3 cell_queue.py --task insert_tubes --data-roots "$G" --out-root "$G" --slots 0,1,2,3,4,5,6,7 --slot-n 8 --t-order "0 0.15 0.3 0.5 0.7 0.9" --cell-order spread 2>/dev/null | wc -l)"
echo "sb_pending=$(cd "$G" && python3 cell_queue.py --task stack_blocks --data-roots "$G" --out-root "$G" --slots 0,1,2,3,4,5,6,7 --slot-n 8 --t-order "0 0.15 0.3 0.5 0.7 0.9" --cell-order spread 2>/dev/null | wc -l)"
echo "--- in-flight claims left ---"
find "$G/takeover" -name ".claim" 2>/dev/null | head -10
} > "$OUT" 2>&1
echo "snapshot written: $OUT"
cat "$OUT" | tail -20
