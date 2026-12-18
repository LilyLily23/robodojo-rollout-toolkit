#!/bin/bash
# t=0.5 supervisor: regenerate paired t=0.5 cells from farm_sync, run pending cells, repeat.
# Usage: t05_loop.sh <gpu> <task> <L>
set -uo pipefail
GPU=${1:?}; TASK=${2:?}; L=${3:?}
M=/mnt/public/hhx/Sim/v2/takeover_wallx
SCR=$M/scripts
PY=/mnt/public/cwy/robodojo-x1pro/env/bin/python
while true; do
  $PY "$SCR/gen_t05_cells.py" "$TASK" >> "$M/logs/t05_gen_${TASK}.log" 2>&1
  CELLS="$M/cells_${TASK}_t05.txt"
  total=$(wc -l < "$CELLS" 2>/dev/null || echo 0)
  done=$(find "$M/$TASK" -path '*/t0.5/best_of_3.json' 2>/dev/null | wc -l)
  pending=$((total - done))
  echo "[t05] $(date) task=$TASK total=$total done=$done pending=$pending"
  if [ "$pending" -gt 0 ]; then
    bash "$SCR/run_takeover_wallx_batch_retry.sh" "$GPU" "$TASK" "$L" "$CELLS"
    echo "[t05] batch exit rc=$? $(date)"
  fi
  sleep 120
done
