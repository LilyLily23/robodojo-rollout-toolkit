#!/bin/bash
# Combined WallX producer: t=0.5 (priority, from farm_sync) then t=0 top-up chunks.
# Usage: prod_loop.sh <gpu> <task> <L>
set -uo pipefail
GPU=${1:?}; TASK=${2:?}; L=${3:?}
M=/mnt/public/hhx/Sim/v2/takeover_wallx
SCR=$M/scripts
PY=/mnt/public/cwy/robodojo-x1pro/env/bin/python
T0_CELLS="$M/cells_${TASK}_t0_sel0.txt"
while true; do
  $PY "$SCR/gen_t05_cells.py" "$TASK" >> "$M/logs/t05_gen_${TASK}.log" 2>&1
  cells05="$M/cells_${TASK}_t05.txt"
  total05=$(wc -l < "$cells05" 2>/dev/null || echo 0)
  done05=$(find "$M/$TASK" -path '*/t0.5/best_of_3.json' 2>/dev/null | wc -l)
  pending05=$((total05 - done05))
  if [ "$pending05" -gt 0 ]; then
    echo "[prod] $(date) $TASK t=0.5 pending=$pending05 -> run"
    bash "$SCR/run_takeover_wallx_batch_retry.sh" "$GPU" "$TASK" "$L" "$cells05"
    echo "[prod] t05 batch exit rc=$? $(date)"
  else
    # t=0 top-up chunk: first 5 cells without best_of_3.json
    tmp="$M/cells_${TASK}_t0_chunk.txt"; : > "$tmp"
    n=0
    if [ -f "$T0_CELLS" ]; then
      while IFS=$'\t' read -r sel lay t rest; do
        d="$M/$TASK/selector${sel}/layout${lay}/t${t}"
        if [ ! -f "$d/best_of_3.json" ]; then
          printf "%s\t%s\t%s\t%s\n" "$sel" "$lay" "$t" "$rest" >> "$tmp"; n=$((n+1))
        fi
        [ "$n" -ge 5 ] && break
      done < "$T0_CELLS"
    fi
    if [ "$n" -gt 0 ]; then
      echo "[prod] $(date) $TASK t=0 top-up chunk=$n -> run"
      bash "$SCR/run_takeover_wallx_batch_retry.sh" "$GPU" "$TASK" "$L" "$tmp"
      echo "[prod] t0 chunk exit rc=$? $(date)"
    else
      echo "[prod] $(date) $TASK idle (no t05 farm data, t0 sel0 done); sleep 180"
      sleep 180
    fi
  fi
  sleep 60
done
