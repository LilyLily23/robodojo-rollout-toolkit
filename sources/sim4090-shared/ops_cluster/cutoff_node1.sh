#!/bin/bash
# node1 end-of-run cutoff: at CUTOFF_AT stop new cells; drain in-flight current cells until
# DRAIN_UNTIL; then kill, snapshot, write final report + unfinished-cell list.
# usage: cutoff_node1.sh [--dry-run]   (env: CUTOFF_AT=07:30 DRAIN_UNTIL=08:00)
set -uo pipefail
ROOT=/mnt/public/hhx/Sim
LOG=/opt/rd_home/logs/cutoff_node1.log
mkdir -p /opt/rd_home/logs
CUTOFF_AT=${CUTOFF_AT:-07:30}; DRAIN_UNTIL=${DRAIN_UNTIL:-08:00}
now(){ date +%s; }
tgt(){ date -d "$(date +%F) $1" +%s; }
report(){
  TS=$(date +%Y%m%d_%H%M%S); OUT=/opt/rd_home/node1_final_report_${TS}.txt
  {
    echo "node1 FINAL RUN REPORT ($(date '+%F %T'))"
    echo "done_best_of_3=$(find "$ROOT/takeover" -name best_of_3.json | wc -l)"
    python3 - "$ROOT" <<'PY'
import json,glob,sys,os,collections
root=sys.argv[1]
c=collections.Counter(); s=collections.Counter()
rows=[]
for f in glob.glob(root+'/takeover/**/best_of_3.json',recursive=True):
    try: j=json.load(open(f))
    except: continue
    k=(j.get('task'),str(j.get('t'))); c[k]+=1; s[k]+=1 if j.get('success') else 0
    rows.append((j.get('task'),str(j.get('t')),j.get('selector'),j.get('layout'),1 if j.get('success') else 0,os.path.getmtime(f),f))
print("total_done=%d success=%d"%(len(rows),sum(s.values())))
print("\nper task/T done/success:")
for k in sorted(c): print("  %-13s t%-5s %d/%d"%(k[0],k[1],s[k],c[k]))
PY
    echo ""
    echo "unfinished cells (task selector layout T):"
    (cd "$ROOT" && for task in stack_blocks insert_tubes; do
       python3 cell_queue.py --task "$task" --data-roots "$ROOT" --out-root "$ROOT" --slots 0,1,2,3,4,5,6,7 --slot-n 8 2>/dev/null | awk -v t="$task" '{print "  "t" "$1" "$2" "$3}'
     done) | head -200
    echo ""
    echo "strikes=$(ls /tmp/rd_strike_* 2>/dev/null | wc -l) poison=$(find "$ROOT/takeover" -name .poison 2>/dev/null | wc -l) crashfiles=$(ls /mnt/public/cwy/robodojo-x1pro/env/lib/python3.11/site-packages/isaacsim/kit/data/Kit/Isaac-Sim/5.1/crash_*.txt 2>/dev/null | wc -l)"
  } > "$OUT"
  cp -f "$OUT" "$ROOT/logs/node1_final_report_${TS}.txt"
  echo "FINAL_REPORT $OUT (shared: $ROOT/logs/node1_final_report_${TS}.txt)"
}
if [ "${1:-}" = "--dry-run" ]; then
  echo "dry-run: would cut at $(tgt "$CUTOFF_AT") ($CUTOFF_AT), drain until $(tgt "$DRAIN_UNTIL") ($DRAIN_UNTIL)"; report; exit 0
fi
echo "$(date '+%F %T') cutoff daemon armed: cut=$CUTOFF_AT drain_until=$DRAIN_UNTIL" >> "$LOG"
while [ "$(now)" -lt "$(tgt "$CUTOFF_AT")" ]; do sleep 60; done
echo "$(date '+%F %T') CUTOFF: stop wrappers (no new passes), keep in-flight python" >> "$LOG"
for p in $(pgrep -f "cluster_worker.sh" 2>/dev/null); do PG=$(ps -o pgid= -p "$p" 2>/dev/null|tr -d ' '); [ -n "$PG" ] && kill -9 -"$PG" 2>/dev/null; done
for p in $(pgrep -f "w_tk_node1.sh" 2>/dev/null); do kill -9 "$p" 2>/dev/null; done
END=$(tgt "$DRAIN_UNTIL")
while [ "$(now)" -lt "$END" ]; do
  left=0
  for p in $(pgrep -f 'takeover_rollout.py --task' 2>/dev/null); do
    log=$(readlink /proc/$p/fd/1 2>/dev/null)
    cell=$(tr '\r' '\n' < "$log" 2>/dev/null | grep -a CELLSTART | tail -1 | sed -E 's/.*CELLSTART ([a-z_]+) s([0-9]+) l([0-9]+) t([0-9.]+).*/\1 selector\2 layout\3 t\4/')
    if [ -n "$cell" ] && [ -f "$ROOT/takeover/${cell// /\/}/best_of_3.json" ]; then kill -9 "$p" 2>/dev/null; else left=$((left+1)); fi
  done
  echo "$(date '+%F %T') drain left=$left" >> "$LOG"
  [ "$left" -eq 0 ] && break
  sleep 30
done
echo "$(date '+%F %T') drain done; killing leftovers + daemons" >> "$LOG"
for p in $(ps -eo pid,args | awk '/[t]akeover_rollout.py/ {print $1}'); do kill -9 "$p" 2>/dev/null; done
for p in $(ps -eo pid,args | awk '/[r]un_tcurve.sh|[c]luster_worker.sh/ {print $1}'); do kill -9 "$p" 2>/dev/null; done
for d in auto_sweep_node1 filter_ops_node1 help_ops_node1 target_watch_node1 progress_trend_node1; do
  for p in $(pgrep -f "${d}.sh" 2>/dev/null); do kill "$p" 2>/dev/null; done
done
date '+%F %T' > /opt/rd_home/FROZEN_AT
bash "$ROOT/ops_cluster/freeze_node1.sh" --snapshot >> "$LOG" 2>&1
report | tee -a "$LOG"
echo "$(date '+%F %T') CUTOFF COMPLETE workers=$(pgrep -fc cluster_worker.sh) rollout=$(pgrep -fc 'takeover_rollout.py')" >> "$LOG"
