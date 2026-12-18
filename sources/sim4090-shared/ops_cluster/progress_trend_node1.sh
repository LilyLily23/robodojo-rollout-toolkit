#!/bin/bash
# 30-min production trend log for node1 (main-grid phase).
set -uo pipefail
ROOT=/mnt/public/hhx/Sim
LOG=/opt/rd_home/logs/progress_trend_node1.log
mkdir -p /opt/rd_home/logs
while true; do
  cd "$ROOT"
  it=$(python3 cell_queue.py --task insert_tubes --data-roots "$ROOT" --out-root "$ROOT" --slots "0,1,2,3,4,5,6,7" --slot-n 8 2>/dev/null | wc -l)
  sb=$(python3 cell_queue.py --task stack_blocks --data-roots "$ROOT" --out-root "$ROOT" --slots "0,1,2,3,4,5,6,7" --slot-n 8 2>/dev/null | wc -l)
  done_total=$(find "$ROOT/takeover" -name best_of_3.json 2>/dev/null | wc -l)
  succ=$(python3 - <<'PY'
import glob,json
n=0
for f in glob.glob('/mnt/public/hhx/Sim/takeover/**/best_of_3.json',recursive=True):
    try:
        if json.load(open(f)).get('success'): n+=1
    except: pass
print(n)
PY
)
  st=$(ls /tmp/rd_strike_* 2>/dev/null | wc -l)
  po=$(find "$ROOT/takeover" -name .poison 2>/dev/null | wc -l)
  cf=$(ls /mnt/public/cwy/robodojo-x1pro/env/lib/python3.11/site-packages/isaacsim/kit/data/Kit/Isaac-Sim/5.1/crash_*.txt 2>/dev/null | wc -l)
  echo "$(date '+%F %H:%M') workers=$(pgrep -fc cluster_worker.sh) it_pending=$it sb_pending=$sb done=$done_total success=$succ strikes=$st poison=$po crashfiles=$cf" >> "$LOG"
  sleep 1800
done
