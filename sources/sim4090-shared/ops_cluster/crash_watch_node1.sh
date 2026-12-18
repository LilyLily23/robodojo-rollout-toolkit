#!/bin/bash
# After every batch-pass crash (rc=139/137/124) purge Kit state immediately; count per tag (60-min window);
# recommend GPU migration if a tag crashes >=3 times in 1h.
set -uo pipefail
ROOT=/mnt/public/hhx/Sim
LOG=/opt/rd_home/logs/crash_watch_node1.log
STATE=/opt/rd_home/crash_watch_state
mkdir -p /opt/rd_home/logs "$STATE"
TAGS="s0 s3 s4 s5 s6 s7"
for tag in $TAGS; do
  f=$ROOT/logs/tcurve_insert_tubes_${tag}.log
  [ -f "$f" ] && grep -acE "BATCH pass=.*rc=(139|137|124)" "$f" 2>/dev/null > "$STATE/$tag.cnt" || echo 0 > "$STATE/$tag.cnt"
done
echo "$(date '+%F %T') crash_watch started" >> "$LOG"
while true; do
  NOW=$(date +%s)
  for tag in $TAGS; do
    f=$ROOT/logs/tcurve_insert_tubes_${tag}.log
    [ -f "$f" ] || continue
    cur=$(grep -acE "BATCH pass=.*rc=(139|137|124)" "$f" 2>/dev/null || echo 0)
    old=$(cat "$STATE/$tag.cnt" 2>/dev/null || echo "$cur")
    if [ "$cur" -gt "$old" ]; then
      n=$((cur-old)); echo "$cur" > "$STATE/$tag.cnt"
      echo "$(date '+%F %T') CRASH tag=$tag +$n total=$cur -> purge kit state" >> "$LOG"
      echo "$NOW $n" >> "$STATE/$tag.hits"
      bash "$ROOT/ops_cluster/purge_kit_state.sh" >> "$LOG" 2>&1 &
    fi
    cnt=$(awk -v now="$NOW" '$1>now-3600{s+=$2} END{print s+0}' "$STATE/$tag.hits" 2>/dev/null || echo 0)
    if [ "${cnt:-0}" -ge 3 ]; then
      if ! grep -q "MIGRATE_RECOMMENDED tag=$tag " "$LOG"; then
        echo "$(date '+%F %T') MIGRATE_RECOMMENDED tag=$tag crashes_last_1h=$cnt" >> "$LOG"
      fi
    fi
  done
  sleep 30
done
