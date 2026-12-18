#!/bin/bash
# Farm r6 monitor: append ep/success/fail + GPU free every 5 min to /opt/rd_home/logs/farm_r6_monitor.log
set -uo pipefail
LOG=/opt/rd_home/logs/farm_r6_monitor.log
G=/mnt/public/hhx/Sim/v2/farm_sync/node2_r6
PY=/mnt/public/cwy/robodojo-x1pro/env/bin/python
while true; do
  stats=$($PY - "$G" <<'PY'
import glob,json,sys
fs=glob.glob(sys.argv[1]+"/pour_liquid_into_cup/selector0/layout*/episode.json")
suc=fail=0
for f in fs:
    try:
        d=json.load(open(f))
        if d.get("success"): suc+=1
        else: fail+=1
    except Exception: pass
print(f"eps={len(fs)} S={suc} F={fail}")
PY
)
  gpu=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader | sed -n '7p;8p' | tr '\n' ' ')
  echo "$(date +%m-%d_%H:%M) $stats | gpu6/7: $gpu" >> "$LOG"
  sleep 300
done
