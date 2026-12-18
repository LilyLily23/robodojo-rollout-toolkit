#!/bin/bash
# Lean final snapshot (single python pass) -> /opt/rd_home/logs/node2_final_snapshot.txt
set -uo pipefail
G=/mnt/public/hhx/Sim
OUT=/opt/rd_home/logs/node2_final_snapshot.txt
{
echo "=== NODE2 FINAL SNAPSHOT $(date +%F_%T) ==="
echo "--- process state ---"
echo "workers=$(ps -eo args | grep -F 'ops/cluster_worker.sh' | grep -v grep | wc -l) run_tcurve=$(ps -eo args | grep -F 'run_tcurve.sh' | grep -v grep | wc -l) takeover_py=$(ps -eo args | grep -c '[t]akeover_rollout.py')"
echo "pi05_6011=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:6011/) kit_janitor=$(ps -eo args | grep -c '[k]it_janitor')"
echo "--- shared done / success by task/T ---"
python3 - "$G" <<'PY'
import glob, json, sys, os
G=sys.argv[1]
tot=0
for task in ("insert_tubes","stack_blocks"):
    for tt in ("0","0.15","0.3","0.5","0.7","0.9"):
        fs=glob.glob(f"{G}/takeover/{task}/selector*/layout*/t{tt}/best_of_3.json")
        suc=0
        for f in fs:
            try:
                if json.load(open(f)).get("success"): suc+=1
            except Exception: pass
        tot+=len(fs)
        if fs: print(f"{task} t{tt} done={len(fs)} success={suc}")
print(f"TOTAL done={tot}")
PY
echo "--- poison/strike ---"
echo "poison=$(find "$G/takeover" -name '.poison' 2>/dev/null | wc -l) strike_files=$(ls /tmp/rd_strike_* 2>/dev/null | wc -l)"
echo "--- remaining incomplete cells (union pending) ---"
cd "$G"
for t in insert_tubes stack_blocks; do
  python3 cell_queue.py --task "$t" --data-roots "$G" --out-root "$G" --slots 0,1,2,3,4,5,6,7 --slot-n 8 --t-order "0 0.15 0.3 0.5 0.7 0.9" --cell-order spread 2>/dev/null | awk -F"\t" -v T="$t" '{print T"/s"$1"/l"$2"/t"$3}'
done
echo "--- remaining count ---"
echo "it_pending=$(cd "$G" && python3 cell_queue.py --task insert_tubes --data-roots "$G" --out-root "$G" --slots 0,1,2,3,4,5,6,7 --slot-n 8 --t-order "0 0.15 0.3 0.5 0.7 0.9" --cell-order spread 2>/dev/null | wc -l)"
echo "sb_pending=$(cd "$G" && python3 cell_queue.py --task stack_blocks --data-roots "$G" --out-root "$G" --slots 0,1,2,3,4,5,6,7 --slot-n 8 --t-order "0 0.15 0.3 0.5 0.7 0.9" --cell-order spread 2>/dev/null | wc -l)"
echo "--- claims left ---"
find "$G/takeover" -name ".claim" 2>/dev/null | head -15
} > "$OUT" 2>&1
echo "written $OUT ($(wc -l < "$OUT") lines)"
tail -30 "$OUT"
