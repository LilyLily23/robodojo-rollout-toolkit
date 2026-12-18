#!/bin/bash
# Supplemental run cutoff: at SUPP_CUT stop launchers; drain in-flight cells until SUPP_DRAIN;
# then kill leftovers and write an incremental report for the supp cell list.
set -uo pipefail
ROOT=/mnt/public/hhx/Sim
LOG=/opt/rd_home/logs/supp_cutoff.log
SUPP_CUT=${SUPP_CUT:-10:30}; SUPP_DRAIN=${SUPP_DRAIN:-10:40}; SUPP_START=${SUPP_START:-09:23}
mkdir -p /opt/rd_home/logs
now(){ date +%s; }; tgt(){ date -d "$(date +%F) $1" +%s; }
echo "$(date '+%F %T') supp cutoff armed cut=$SUPP_CUT drain=$SUPP_DRAIN start=$SUPP_START" >> "$LOG"
while [ "$(now)" -lt "$(tgt "$SUPP_CUT")" ]; do sleep 30; done
echo "$(date '+%F %T') SUPP CUTOFF: stop launchers (no new processes)" >> "$LOG"
for p in $(pgrep -f "supp_launch.sh" 2>/dev/null); do kill -9 "$p" 2>/dev/null; done
END=$(tgt "$SUPP_DRAIN")
while [ "$(now)" -lt "$END" ]; do
  left=0
  for p in $(pgrep -f 'takeover_rollout.py' 2>/dev/null); do
    cmd=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null || true)
    echo "$cmd" | grep -q 'supp_s2' || continue
    log=$(readlink /proc/$p/fd/1 2>/dev/null || true)
    cell=$(tr '\r' '\n' < "$log" 2>/dev/null | grep -a CELLSTART | tail -1 | sed -E 's/.*CELLSTART ([a-z_]+) s([0-9]+) l([0-9]+) t([0-9.]+).*/\1 selector\2 layout\3 t\4/')
    if [ -n "$cell" ] && [ -f "$ROOT/takeover/${cell// /\/}/best_of_3.json" ]; then kill -9 "$p" 2>/dev/null; else left=$((left+1)); fi
  done
  echo "$(date '+%F %T') supp drain left=$left" >> "$LOG"
  [ "$left" -eq 0 ] && break
  sleep 20
done
for p in $(ps -eo pid,args | awk '/[t]akeover_rollout.py/ {print $1}'); do
  tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q 'supp_s2' && kill -9 "$p" 2>/dev/null
done
for p in $(pgrep -f "supp_launch.sh" 2>/dev/null); do kill -9 "$p" 2>/dev/null; done
TS=$(date +%Y%m%d_%H%M%S); OUT=/opt/rd_home/supp_s2_incremental_${TS}.txt
python3 - "$OUT" "$SUPP_START" <<'PY' >> "$LOG"
import sys, os, json, time
out, start_hhmm = sys.argv[1], sys.argv[2]
root='/mnt/public/hhx/Sim'
start=time.mktime(time.strptime(time.strftime('%Y-%m-%d ')+start_hhmm, '%Y-%m-%d %H:%M'))
rows=[]
for ln in open('/tmp/supp_s2_cells.txt'):
    p=ln.split()
    if len(p)<4: continue
    sel,lay,t,traj=p[0],p[1],p[2],p[3]
    d=f"{root}/takeover/insert_tubes/selector{sel}/layout{lay}/t{float(t):g}"
    b=os.path.join(d,'best_of_3.json')
    if os.path.exists(b):
        try: j=json.load(open(b))
        except: j={}
        m=os.path.getmtime(b)
        rows.append(("DONE_NEW" if m>start else "DONE_EARLIER", sel, lay, t, 1 if j.get('success') else 0, time.strftime('%H:%M:%S',time.localtime(m))))
    else:
        rows.append(("MISSING", sel, lay, t, 0, ""))
lines=["supplemental selector2 incremental report  "+time.strftime('%F %T')]
for r in rows: lines.append("  %-11s s%s l%-3s t%-6s success=%d mtime=%s"%r)
lines.append("  summary: done_new=%d done_earlier=%d missing=%d / total=%d"%(
    sum(1 for r in rows if r[0]=='DONE_NEW'), sum(1 for r in rows if r[0]=='DONE_EARLIER'),
    sum(1 for r in rows if r[0]=='MISSING'), len(rows)))
open(out,'w').write("\n".join(lines)+"\n")
print("\n".join(lines))
PY
cp -f "$OUT" "$ROOT/logs/supp_s2_incremental_${TS}.txt"
echo "$(date '+%F %T') SUPP COMPLETE report=$OUT (shared: $ROOT/logs/supp_s2_incremental_${TS}.txt)" >> "$LOG"
