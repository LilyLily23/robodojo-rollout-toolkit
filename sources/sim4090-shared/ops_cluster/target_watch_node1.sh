#!/bin/bash
# S4 budget target watch (Lead): it t0.5>=5, it t0.7>=4, it t0.9>=5, sb t0.9>=6
set -uo pipefail
LOG=/opt/rd_home/logs/target_status_node1.log
mkdir -p /opt/rd_home/logs
prev=""
while true; do
  out=$(python3 - <<'PY'
import json,glob
cells={}
for f in glob.glob('/mnt/public/hhx/Sim/takeover/**/best_of_3.json',recursive=True):
    try: j=json.load(open(f))
    except: continue
    cells.setdefault((j.get('task'),str(j.get('t'))),[]).append(1 if j.get('success') else 0)
def n(tk,t):
    v=cells.get((tk,t),[]); return sum(v),len(v)
a=n('insert_tubes','0.5'); b=n('insert_tubes','0.7'); c=n('insert_tubes','0.9'); d=n('stack_blocks','0.9')
met = int(a[0]>=5 and b[0]>=4 and c[0]>=5 and d[0]>=6)
print(f"it05={a[0]}/{a[1]} it07={b[0]}/{b[1]} it09={c[0]}/{c[1]} sb09={d[0]}/{d[1]} met={met}")
PY
)
  if [ "$out" != "$prev" ]; then
    echo "$(date +%H:%M:%S) $out" >> "$LOG"
    prev="$out"
    case "$out" in *"met=1") date '+%Y-%m-%d %H:%M:%S' > /opt/rd_home/TARGETS_MET
      echo "$(date +%H:%M:%S) TARGETS_MET" >> "$LOG";; esac
  fi
  sleep 120
done
