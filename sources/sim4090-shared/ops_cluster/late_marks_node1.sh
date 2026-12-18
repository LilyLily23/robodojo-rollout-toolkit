#!/bin/bash
# Writes a compact progress snapshot at 07:00/07:15/07:30/07:45/08:00 for the final sprint.
set -uo pipefail
ROOT=/mnt/public/hhx/Sim
LOG=/opt/rd_home/logs/late_marks.log
mkdir -p /opt/rd_home/logs
M() {
  local d=$1
  local it sb it_pending
  cd "$ROOT"
  it_pending=$(python3 cell_queue.py --task insert_tubes --data-roots "$ROOT" --out-root "$ROOT" --slots 0,1,2,3,4,5,6,7 --slot-n 8 2>/dev/null | wc -l)
  sb=$(python3 cell_queue.py --task stack_blocks --data-roots "$ROOT" --out-root "$ROOT" --slots 0,1,2,3,4,5,6,7 --slot-n 8 2>/dev/null | wc -l)
  out=/opt/rd_home/logs/mark_${d//:}.txt
  {
    echo "MARK $d $(date '+%F %T')"
    echo "done=$(find "$ROOT/takeover" -name best_of_3.json | wc -l) it_pending=$it_pending sb_pending=$sb"
    for s in 0 1 2 3 4 5 6 7; do printf "s%s=%s " "$s" "$(python3 cell_queue.py --task insert_tubes --data-roots "$ROOT" --out-root "$ROOT" --slots "$s" --slot-n 8 2>/dev/null | wc -l)"; done; echo
    echo "workers=$(pgrep -fc cluster_worker.sh) rollout=$(pgrep -fc 'takeover_rollout.py') strikes=$(ls /tmp/rd_strike_* 2>/dev/null|wc -l) poison=$(find "$ROOT/takeover" -name .poison 2>/dev/null|wc -l) crashfiles=$(ls /mnt/public/cwy/robodojo-x1pro/env/lib/python3.11/site-packages/isaacsim/kit/data/Kit/Isaac-Sim/5.1/crash_*.txt 2>/dev/null|wc -l)"
    echo "cutoff_log_tail:"; tail -3 /opt/rd_home/logs/cutoff_node1.log 2>/dev/null | sed 's/^/  /'
  } > "$out"
  echo "$(date '+%F %T') wrote $out" >> "$LOG"
}
for t in 07:00 07:15 07:30 07:45 08:00 08:15 08:30 08:45 09:00; do
  while [ "$(date +%H:%M)" != "$t" ]; do sleep 20; done
  M "$t"
done
