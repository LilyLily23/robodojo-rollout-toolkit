#!/bin/bash
# Clear strike counters + .poison files for the 2 poisoned cells; report status/rate/remaining by T.
set -uo pipefail
G=/mnt/public/hhx/Sim
L=/opt/rd_home/logs
echo "=== clear_poison $(date +%F_%T) ===" | tee -a "$L/clear_poison.log"
echo "--- poison files before ---" | tee -a "$L/clear_poison.log"
find "$G/takeover" -name ".poison" 2>/dev/null | tee -a "$L/clear_poison.log"
for cell in "$G/takeover/insert_tubes/selector0/layout10/t0" "$G/takeover/stack_blocks/selector0/layout38/t0.9"; do
  [ -e "$cell/.poison" ] && { rm -f "$cell/.poison"; echo "removed $cell/.poison" | tee -a "$L/clear_poison.log"; }
done
rm -f /tmp/rd_strike_* 2>/dev/null
echo "strike counters cleared: $(ls /tmp/rd_strike_* 2>/dev/null | wc -l) left" | tee -a "$L/clear_poison.log"
echo "--- cell states after ---" | tee -a "$L/clear_poison.log"
for cell in "$G/takeover/insert_tubes/selector0/layout10/t0" "$G/takeover/stack_blocks/selector0/layout38/t0.9"; do
  echo "$cell: $(ls -A "$cell" 2>/dev/null | tr '\n' ' ')" | tee -a "$L/clear_poison.log"
done
echo "--- done per task/T ---"
for t in insert_tubes stack_blocks; do for tt in 0 0.15 0.3 0.5 0.7 0.9; do
  d=$(find "$G/takeover/$t" -path "*/t$tt/best_of_3.json" 2>/dev/null | wc -l)
  [ "$d" != "0" ] && echo "$t t$tt done=$d"
done; done
echo "--- pending per task/T (union slots 0-7) ---"
cd "$G"
for t in insert_tubes stack_blocks; do
  echo "$t:"; python3 cell_queue.py --task "$t" --data-roots "$G" --out-root "$G" --slots 0,1,2,3,4,5,6,7 --slot-n 8 --t-order "0 0.15 0.3 0.5 0.7 0.9" --cell-order spread 2>/dev/null | awk -F"\t" '{print $3}' | sort -n | uniq -c
done
echo "global done=$(find "$G/takeover" -name best_of_3.json 2>/dev/null | wc -l)"
