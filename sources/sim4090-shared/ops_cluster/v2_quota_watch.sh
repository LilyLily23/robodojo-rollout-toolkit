#!/bin/bash
# Stop a task's 2 workers once its v2 success count reaches the quota (100).
set -uo pipefail
ROOT=/mnt/public/hhx/Sim
LOG=/opt/rd_home/logs/v2_quota.log
mkdir -p /opt/rd_home/logs
TASKS="fold_clothes pour_liquid_into_cup make_kong build_tower"
while true; do
  for t in $TASKS; do
    [ -f "/opt/rd_home/v2_quota_${t}" ] && continue
    n=$(python3 - "$t" <<'PY'
import glob,json,sys
t=sys.argv[1]; n=0
for f in glob.glob(f'/mnt/public/hhx/Sim/v2/takeover/{t}/**/best_of_3.json',recursive=True):
    try:
        if json.load(open(f)).get('success'): n+=1
    except: pass
print(n)
PY
)
    echo "$(date '+%F %T') $t success=$n" >> "$LOG"
    if [ "${n:-0}" -ge 100 ]; then
      echo "$(date '+%F %T') QUOTA reached $t success=$n -> stopping its workers" >> "$LOG"
      for p in $(pgrep -f "v2_expert_launch.sh $t" 2>/dev/null); do PG=$(ps -o pgid= -p "$p" 2>/dev/null|tr -d ' '); [ -n "$PG" ] && kill -9 -"$PG" 2>/dev/null; done
      for p in $(ps -eo pid,args | awk '/[t]akeover_rollout.py/ {print $1}'); do tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q -- "--task $t " && kill -9 "$p" 2>/dev/null; done
      date '+%F %T' > "/opt/rd_home/v2_quota_${t}"
    fi
  done
  sleep 120
done
