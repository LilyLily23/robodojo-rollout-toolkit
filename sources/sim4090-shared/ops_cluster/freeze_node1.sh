#!/bin/bash
# node1 freeze (Lead): drain in-flight cells <=5 min, stop workers + automation daemons,
# snapshot best_of_3 mtime list, KEEP kit_janitor/probe/watchdog/tunnels.
# usage: freeze_node1.sh [--status|--snapshot|--apply]
set -uo pipefail
ROOT=/mnt/public/hhx/Sim
MODE=${1:---status}
workers(){ pgrep -af "cluster_worker.sh" | grep -v grep; }
daemons(){ pgrep -af "(auto_sweep_node1|filter_ops_node1|target_watch_node1)\.sh" | grep -v grep; }
keep(){ pgrep -af "(kit_janitor|tunnels_node1_5|hang_watchdog|stability_probe)" | grep -v grep; }
status(){
  echo "== WOULD KILL: workers =="; workers
  echo "== WOULD KILL: daemons =="; daemons
  echo "== KEEP =="; keep
  echo "== tunnels =="; for p in 7201 7202 7203 7204 7206 7207 7208 7209 7210 7212 7214; do printf "%s=%s " "$p" "$(curl -s -o /dev/null -w '%{http_code}' --max-time 4 http://127.0.0.1:$p/)"; done; echo
  echo "== isaac procs: $(pgrep -fc 'takeover_rollout.py') (batch: $(pgrep -af takeover_rollout.py | grep -c cells-file)) =="
}
snapshot(){
  TS=$(date +%Y%m%d_%H%M%S); OUT=/opt/rd_home/freeze_snapshot_${TS}.tsv
  python3 - "$OUT" <<'PY'
import glob,json,os,sys,time,collections
out=sys.argv[1]; rows=[]
for b in glob.glob('/mnt/public/hhx/Sim/takeover/**/best_of_3.json',recursive=True):
    try: j=json.load(open(b))
    except: j={}
    rows.append((j.get('task'),str(j.get('t')),j.get('selector'),j.get('layout'),1 if j.get('success') else 0,j.get('attempts'),
                 time.strftime('%Y-%m-%dT%H:%M:%S',time.localtime(os.path.getmtime(b))),b))
rows.sort(key=lambda r:(str(r[0]),str(r[1]),str(r[2]),str(r[3])))
with open(out,'w') as f:
    f.write("task\tt\tselector\tlayout\tsuccess\tattempts\tmtime\tpath\n")
    for r in rows: f.write("\t".join(map(str,r))+"\n")
c=collections.Counter(); s=collections.Counter()
for r in rows: c[(r[0],r[1])]+=1; s[(r[0],r[1])]+=r[4]
print("SNAPSHOT",out,"rows=%d"%len(rows))
for k in sorted(c): print("  %-13s t%-4s success=%d/%d"%(k[0],k[1],s[k],c[k]))
PY
}
drain(){
  echo "draining: stop wrappers so no new cells are queued..."
  for p in $(pgrep -f "cluster_worker.sh" 2>/dev/null); do PG=$(ps -o pgid= -p "$p"|tr -d ' '); [ -n "$PG" ] && kill -9 -"$PG" 2>/dev/null; done
  sleep 2
  END=$(( $(date +%s) + 300 ))
  while [ "$(date +%s)" -lt "$END" ]; do
    left=0
    for p in $(pgrep -f 'takeover_rollout.py --task' 2>/dev/null); do
      log=$(readlink /proc/$p/fd/1 2>/dev/null)
      cell=$(tr '\r' '\n' < "$log" 2>/dev/null | grep -a CELLSTART | tail -1 | sed -E 's/.*CELLSTART ([a-z_]+) s([0-9]+) l([0-9]+) t([0-9.]+).*/\1 selector\2 layout\3 t\4/')
      if [ -n "$cell" ]; then
        cellpath=${cell// /\/}
        if [ -f "$ROOT/takeover/$cellpath/best_of_3.json" ]; then kill -9 "$p" 2>/dev/null; else left=$((left+1)); fi
      else left=$((left+1)); fi
    done
    [ "$left" -eq 0 ] && break
    sleep 5
  done
  echo "after drain: rollout=$(pgrep -fc 'takeover_rollout.py')"
  for p in $(ps -eo pid,args | awk '/[t]akeover_rollout.py/ {print $1}'); do kill -9 "$p" 2>/dev/null; done
  for p in $(ps -eo pid,args | awk '/[r]un_tcurve.sh|[c]luster_worker.sh/ {print $1}'); do kill -9 "$p" 2>/dev/null; done
}
case "$MODE" in
  --status) status;;
  --snapshot) snapshot;;
  --apply)
    { date '+%F %T'; status; } > /opt/rd_home/logs/freeze_pre.txt 2>&1
    drain
    for d in auto_sweep_node1.sh filter_ops_node1.sh target_watch_node1.sh; do
      for p in $(pgrep -f "$d" 2>/dev/null); do kill "$p" 2>/dev/null; done
    done
    date '+%F %T' > /opt/rd_home/FROZEN_AT
    echo "FROZEN $(cat /opt/rd_home/FROZEN_AT)" >> /opt/rd_home/logs/freeze.log
    snapshot | tee -a /opt/rd_home/logs/freeze.log
    echo "== post-freeze =="; status
    ;;
  *) echo "usage: $0 [--status|--snapshot|--apply]"; exit 2;;
esac
