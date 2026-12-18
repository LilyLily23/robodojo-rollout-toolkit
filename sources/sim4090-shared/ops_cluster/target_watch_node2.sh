#!/bin/bash
# Watch S4 targets: it t0.5>=5, it t0.7>=4, it t0.9>=5, sb t0.9>=6. Writes target_status.log.
set -uo pipefail
G=/mnt/public/hhx/Sim
LOG=/opt/rd_home/logs/target_status.log
cnt(){ local tot=0 suc=0 f s; for f in "$G"/takeover/$1/selector*/layout*/t$2/best_of_3.json; do [ -f "$f" ] || continue; tot=$((tot+1)); s=$(python3 -c "import json,sys;print(1 if json.load(open(sys.argv[1])).get('success') else 0)" "$f" 2>/dev/null || echo 0); suc=$((suc+s)); done; echo "$tot:$suc"; }
last=""
while true; do
  i5=$(cnt insert_tubes 0.5); i7=$(cnt insert_tubes 0.7); i9=$(cnt insert_tubes 0.9); s9=$(cnt stack_blocks 0.9)
  s5=${i5#*:}; s7=${i7#*:}; s9i=${i9#*:}; s9s=${s9#*:}
  met=0; [ "$s5" -ge 5 ] && [ "$s7" -ge 4 ] && [ "$s9i" -ge 5 ] && [ "$s9s" -ge 6 ] && met=1
  line="it0.5=$i5 it0.7=$i7 it0.9=$i9 sb0.9=$s9 met=$met"
  if [ "$line" != "$last" ]; then echo "$(date '+%F %T') $line" >> "$LOG"; last="$line"; fi
  if [ "$met" = "1" ] && [ ! -f /opt/rd_home/TARGETS_MET ]; then date '+%F %T' > /opt/rd_home/TARGETS_MET; echo "TARGETS_MET $(date '+%F %T')" >> "$LOG"; fi
  sleep 120
done
