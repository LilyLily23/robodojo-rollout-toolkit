#!/bin/bash
# node2 production freeze (Lead 13:35 spec v3):
#   drain: wait up to 5 min until EACH worker crossed a cell boundary (CELLEND for its in-flight cell)
#   then stop daemons -> kill workers -> precise snapshot (cell key + mtime) -> verify keepalive.
#   keeps Pi_05(6011)/kit_janitor/tunnels; no restart afterwards.
# usage: freeze_node2.sh [--status|--dry-run|--apply]
set -uo pipefail
OPS=/mnt/public/hhx/Sim/ops_cluster
G=/mnt/public/hhx/Sim
LOG=/opt/rd_home/logs/freeze_node2.log
SNAP=/opt/rd_home/logs/freeze_cell_snapshot.tsv
SNAPTXT=/opt/rd_home/logs/freeze_cell_snapshot.txt
MODE=${1:-apply}
BLOGS=$(ls /opt/rd_cell_logs/batch_*.log 2>/dev/null || true)

status(){
  echo "=== node2 freeze STATUS ($(date '+%F %T')) ==="
  echo "--- PI_05 / KEEPER (must survive) ---"
  ps -eo pid,etime,args | grep -E "setup_policy_server|kit_janitor" | grep -v grep | cut -c1-110
  echo "pi05_6011=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:6011/)"
  echo "--- tunnels (must survive) ---"
  for p in 7211 7212 7213 7214 7215 7216 7217; do printf '%s=%s ' $p $(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:$p/); done; echo
  echo "--- WILL BE KILLED: daemons ---"
  pgrep -af "(auto_sweep_node2|filter_ops_node2|target_watch_node2|tail_switch_node2|sb_to_it_node2|start_bowls_monitor|bowls_monitor)\.sh" 2>/dev/null || echo "(none)"
  echo "--- WILL BE KILLED: tk workers ---"
  ps -eo pid,etime,args | grep "ops/cluster_worker" | grep -v grep | cut -c1-115
  echo "--- in-flight cells per batch log (last CELLSTART after last CELLEND) ---"
  for f in $BLOGS; do
    last_s=$(grep -an CELLSTART "$f" 2>/dev/null | tail -1 | cut -d: -f1)
    last_e=$(grep -an CELLEND "$f" 2>/dev/null | tail -1 | cut -d: -f1)
    [ -z "$last_s" ] && continue
    if [ -z "$last_e" ] || [ "$last_s" -gt "$last_e" ]; then st="IN-FLIGHT"; else st="idle-at-boundary"; fi
    echo "$(basename "$f"): $st  [$(grep -a CELLSTART "$f" | tail -1 | cut -c1-90)]"
  done
  echo "--- tk processes now: $(ps -eo pid,args | grep -E 'takeover_rollout|run_tcurve|ops/cluster_worker' | grep -v grep | wc -l) ---"
  echo "=== END STATUS ==="
}
if [ "$MODE" = "--status" ] || [ "$MODE" = "--dry-run" ]; then status; exit 0; fi
if [ "$MODE" != "--apply" ] && [ "$MODE" != "freeze" ]; then echo "usage: freeze_node2.sh [--status|--dry-run|--apply]" >&2; exit 2; fi

drain(){
  [ -z "$BLOGS" ] && { echo "[drain] no batch logs"; return; }
  declare -A base
  for f in $BLOGS; do base[$f]=$(grep -ac CELLEND "$f" 2>/dev/null | head -1); done
  local t0=$(( $(date +%s) + 300 )) all
  echo "[drain] waiting up to 5min for each worker to finish its in-flight cell ($(date +%H:%M:%S))"
  while [ "$(date +%s)" -lt "$t0" ]; do
    all=1; msg=""
    for f in $BLOGS; do
      cur=$(grep -ac CELLEND "$f" 2>/dev/null | head -1); cur=${cur:-0}
      if [ "$cur" -gt "${base[$f]}" ]; then msg="$msg $(basename "$f"):done"; else msg="$msg $(basename "$f"):wait"; all=0; fi
    done
    echo "[drain] $(date +%H:%M:%S)$msg"
    [ "$all" = "1" ] && { echo "[drain] ALL workers crossed a cell boundary -> kill now $(date +%H:%M:%S)"; return 0; }
    sleep 10
  done
  echo "[drain] timeout 300s; proceeding (incomplete cells listed in snapshot)"
}
snapshot(){
  {
  echo "=== FREEZE CELL SNAPSHOT $(date '+%F %T') (epoch $(date +%s)) ==="
  echo "--- per-T done/success ---"
  for spec in "insert_tubes 0.5" "insert_tubes 0.7" "insert_tubes 0.9" "stack_blocks 0.5" "stack_blocks 0.7" "stack_blocks 0.9"; do
    set -- $spec; tot=0; suc=0
    for f in "$G"/takeover/$1/selector*/layout*/t$2/best_of_3.json; do
      [ -f "$f" ] || continue; tot=$((tot+1))
      s=$(python3 -c "import json,sys;print(1 if json.load(open(sys.argv[1])).get('success') else 0)" "$f" 2>/dev/null || echo 0); suc=$((suc+s))
    done
    echo "$1 t$2 done=$tot success=$suc"
  done
  echo "--- total best_of_3 = $(find "$G/takeover" -name best_of_3.json 2>/dev/null | wc -l) ---"
  echo "--- newest 25 best_of_3 (mtime) ---"
  find "$G/takeover" -name best_of_3.json -printf '%TY-%Tm-%Td %TH:%TM:%TS %p\n' 2>/dev/null | sort | tail -25
  echo "--- claims at freeze (LIVE=matches a live batch worker current cell) ---"
  for f in $BLOGS; do
    line=$(grep -a CELLSTART "$f" | tail -1); [ -z "$line" ] && continue
    task=$(echo "$line" | awk '{print $3}'); sel=$(echo "$line" | awk '{print $4}' | sed 's/^s//')
    lay=$(echo "$line" | awk '{print $5}' | sed 's/^l//'); tt=$(echo "$line" | awk '{print $6}' | sed 's/^t//')
    c="$G/takeover/$task/selector$sel/layout$lay/t$tt/.claim"
    [ -d "$c" ] && echo "LIVE  $task s$sel l$lay t$tt"
  done
  echo "--- incomplete cells (attempt files, no best_of_3, mtime last 3h) ---"
  python3 - <<'PY'
import glob, os, time
G='/mnt/public/hhx/Sim'; now=time.time(); bad=[]
for d in glob.glob(G+'/takeover/*/selector*/layout*/t*'):
    if not os.path.isdir(d) or os.path.exists(os.path.join(d,'best_of_3.json')): continue
    att=glob.glob(os.path.join(d,'attempt*_episode.json'))
    if not att: continue
    m=max(os.path.getmtime(f) for f in att)
    if now-m < 3*3600: bad.append((m,d,[os.path.basename(f) for f in att]))
for m,d,files in sorted(bad): print(time.strftime('%H:%M:%S', time.localtime(m)), d, files)
print('incomplete_count=%d' % len(bad))
PY
  } > "$SNAPTXT" 2>&1
  python3 - <<'PY' > "$SNAP"
import glob, json, os, time
G='/mnt/public/hhx/Sim'
print("cell_key\tmtime_iso\tmtime_epoch\tsuccess\tattempts\tsteps\tfinal_score\texpert_port")
rows=[]
for f in glob.glob(G+'/takeover/*/selector*/layout*/t*/best_of_3.json'):
    d=os.path.dirname(f); rel=os.path.relpath(d, G+'/takeover')
    try: j=json.load(open(f))
    except Exception: j={}
    m=os.path.getmtime(f)
    rows.append((m,rel,j.get('success'),j.get('attempts'),j.get('steps'),j.get('final_score'),j.get('expert_port')))
for m,rel,s,a,st,fs,ep in sorted(rows):
    print(f"{rel}\t{time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(m))}\t{m:.0f}\t{s}\t{a}\t{st}\t{fs}\t{ep}")
PY
  echo "snapshot: $SNAPTXT ; tsv: $SNAP ($(wc -l < "$SNAP") rows)"
}

{
echo "=== FREEZE START $(date '+%F %T') ==="
drain
echo "--- stop daemons ---"
for pid in $(pgrep -f "(auto_sweep_node2|filter_ops_node2|target_watch_node2|tail_switch_node2|sb_to_it_node2|start_bowls_monitor|bowls_monitor)\.sh" 2>/dev/null); do echo "kill daemon $pid"; kill "$pid" 2>/dev/null; done
sleep 2
echo "--- kill cluster_worker loops (no restart possible) ---"
for pid in $(ps -eo pid,args | grep "ops/cluster_worker" | grep -v grep | awk '{print $1}'); do bash "$OPS/kill_worker_tree.sh" "$pid" | tail -1; done
sleep 2
echo "--- kill leftover run_tcurve / batch takeover ---"
for pat in "run_tcurve.sh" "takeover_rollout.py"; do
  for pid in $(ps -eo pid,args | grep -F "$pat" | grep -v grep | awk '{print $1}'); do kill -TERM "$pid" 2>/dev/null; done
done
sleep 3
for pat in "run_tcurve.sh" "takeover_rollout.py"; do
  for pid in $(ps -eo pid,args | grep -F "$pat" | grep -v grep | awk '{print $1}'); do echo "KILL $pid $pat"; kill -9 "$pid" 2>/dev/null; done
done
for port in 7211 7212 7213 7214 7215 7216 7217; do
  for pid in $(ps -eo pid,ppid,args | awk -v p="$port" '$2==1 && index($0,"takeover_rollout.py") && index($0,"--server "p" "){print $1}'); do
    PG=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' '); echo "kill escaped pid=$pid pgid=${PG:-?}"; [ -n "${PG:-}" ] && kill -9 -"$PG" 2>/dev/null
  done
done
sleep 2
echo "tk procs left=$(ps -eo pid,args | grep -E 'takeover_rollout|run_tcurve|ops/cluster_worker' | grep -v grep | wc -l)"
snapshot
status
echo "=== FREEZE DONE $(date '+%F %T') ==="
} 2>&1 | tee -a "$LOG"
