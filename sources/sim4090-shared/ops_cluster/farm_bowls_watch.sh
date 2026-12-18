#!/bin/bash
# Stop farm when >=24 valid seeds; write report.
set -uo pipefail
G=/mnt/public/hhx/Sim
LOG=/opt/rd_home/logs/farm_bowls_report.txt
while true; do
  read -r valid total layouts resets < <(python3 - <<'PY'
import glob, json
ok=[]; tot=0; resets=[]
for f in glob.glob("/mnt/public/hhx/Sim/farm/stack_bowls_random/selector0/layout*/episode.json"):
    tot+=1
    try: d=json.load(open(f))
    except Exception: continue
    if int(d.get("steps") or 0)>0 and d.get("success") is False: ok.append(d.get("layout"))
print(len(ok), tot, ",".join(map(str,sorted(ok))), len(resets))
PY
)
  if [ "${valid:-0}" -ge 24 ]; then
    # kill farm wrapper+rollout
    for pid in $(ps -eo pid,args | grep "[w]_farm_node2.sh 5 stack_bowls_random" | awk '{print $1}'); do kill -TERM -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null; done
    sleep 2
    for pid in $(ps -eo pid,args | grep "[f]arm_rollout.py" | awk '{print $1}'); do pg=$(ps -o pgid= -p "$pid" | tr -d ' '); kill -TERM -"$pg" 2>/dev/null; done
    sleep 3
    for pid in $(ps -eo pid,args | grep "[f]arm_rollout.py" | awk '{print $1}'); do kill -9 "$pid" 2>/dev/null; done
    {
    echo "=== FARM BOWLS REPORT $(date +%F_%T) ==="
    echo "valid_seeds=$valid total_episodes=$total layouts=$layouts"
    echo "--- episode details ---"
    for f in /mnt/public/hhx/Sim/farm/stack_bowls_random/selector0/layout*/episode.json; do
      python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print('layout%s success=%s steps=%s wall=%.0fs'%(d.get('layout'),d.get('success'),d.get('steps'),float(d.get('wall_s') or 0)))" "$f" 2>/dev/null
    done
    echo "--- reset-failed layouts ---"
    grep -a "reset failed" /opt/rd_home/logs/w_farm_g5_stack_bowls_random_s0.log | tail -40
    } > "$LOG" 2>&1
    # also stop new farm process if restarted later (leave GPU5 free)
    echo "farm stopped at valid=$valid"
    break
  fi
  sleep 60
done
