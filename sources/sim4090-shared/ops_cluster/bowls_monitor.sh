#!/bin/bash
# Monitor bowls rollout: per-tag CELL counts, episode/success, step deltas, farm; dump suffix npz of new attempts.
set -uo pipefail
G=/mnt/public/hhx/Sim
DUMP=$G/bowls_action_dumps
LOG=/opt/rd_home/logs/bowls_monitor.log
mkdir -p "$DUMP"
echo "=== bowls_monitor start $(date +%F_%T) ===" >> "$LOG"
prev=""
for i in $(seq 1 40); do
  now=$(date +%H:%M:%S)
  tags=""
  for f in /opt/rd_cell_logs/batch_stack_bowls_random_s*.log; do
    tag=$(basename "$f" | sed "s/batch_stack_bowls_random_//;s/\.log//")
    s=$(grep -ac CELLSTART "$f" 2>/dev/null | head -1); s=${s:-0}
    e=$(grep -ac CELLEND "$f" 2>/dev/null | head -1); e=${e:-0}
    st=$(tr "\r" "\n" < "$f" 2>/dev/null | grep -ac "env0 step"); st=${st:-0}
    tags="$tags ${tag}:S${s}/E${e}/st${st}"
  done
  # episodes
  ep=$(find "$G/takeover/stack_bowls_random" -name "attempt*_episode.json" 2>/dev/null | wc -l)
  suc=$(find "$G/takeover/stack_bowls_random" -name "best_of_3.json" 2>/dev/null | while read -r f; do python3 -c "import json,sys;print(1 if json.load(open(sys.argv[1])).get('success') else 0)" "$f" 2>/dev/null; done | grep -c 1 || true)
  # dump new suffix npz (before stale-clean on reclaim)
  find "$G/takeover/stack_bowls_random" -name "attempt*_suffix.npz" -newermt "-3 minutes" 2>/dev/null | while read -r f; do
    rel=${f#"$G/takeover/"}
    dst="$DUMP/$rel"; mkdir -p "$(dirname "$dst")"; cp -p "$f" "$dst" 2>/dev/null
  done
  farm=$(python3 -c "
import glob,json
n=0
for f in glob.glob('$G/farm/stack_bowls_random/selector0/layout*/episode.json'):
    try: d=json.load(open(f))
    except: continue
    if int(d.get('steps') or 0)>0 and d.get('success') is False: n+=1
print(n)")
  w=$(ps -eo args | grep -F "ops/cluster_worker.sh" | grep -v grep | wc -l)
  echo "$now workers=$w epochs=$ep best3_success=$suc farm=$farm $tags" >> "$LOG"
  sleep 60
done
echo "=== bowls_monitor end $(date +%F_%T) ===" >> "$LOG"
