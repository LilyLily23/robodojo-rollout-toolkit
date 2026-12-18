#!/bin/bash
# Append a compact VPP2 make_kong status snapshot every 10 min until 48/48.
# Read-only w.r.t. the run; writes only to logs/monitor_vpp2.log.
OUT=/mnt/public/hhx/Sim/v2/takeover_4090/out/vpp2
LOG=/mnt/public/hhx/Sim/v2/takeover_vpp2/logs/monitor_vpp2.log
BIN=/mnt/public/hhx/Sim/v2/takeover_vpp2/bin
mkdir -p "$(dirname "$LOG")"
while true; do
  ts=$(date -Is)
  n=$(pgrep -f "takeover_restore_vpp2[.]py" | wc -l)
  wd=$(pgrep -f "watchdog_vpp2[.]sh" | wc -l)
  done=$(find "$OUT" -name best_of_3.json 2>/dev/null | wc -l)
  echo "=== $ts workers=$n watchdog=$wd cells_done=$done/48" >> "$LOG"
  python3 "$BIN/report_vpp2_full.py" 2>/dev/null | sed -n '1,6p' >> "$LOG"
  if [ "$done" -ge 48 ]; then
    echo "ALL 48 DONE at $ts" >> "$LOG"
    break
  fi
  sleep 600
done
