#!/bin/bash
# Continuous WallX producer with priority: t=0.5 paired > fork matrix > t=0 top-up.
# Usage: prod_queue.sh <gpu> <task> <L> <server_port>
set -uo pipefail
GPU=${1:?}; TASK=${2:?}; L=${3:?}; SRV=${4:?}
M=/mnt/public/hhx/Sim/v2/takeover_wallx
SCR=$M/scripts
PY=/mnt/public/cwy/robodojo-x1pro/env/bin/python
T0="$M/cells_${TASK}_t0_all.txt"
FORK="$M/cells_${TASK}_fork.txt"
mkdir -p "$M/logs"
while true; do
  flock -x /tmp/gen05_${TASK}.lock -c "$PY $SCR/gen_t05_cells.py $TASK" >> "$M/logs/t05_gen_${TASK}.log" 2>&1
  T05="$M/cells_${TASK}_t05.txt"
  got=0
  for stage in t05 fork t0; do
    case $stage in
      t05) SRC=$T05; LIM=0 ;;
      fork) SRC=$FORK; LIM=0 ;;
      t0)  SRC=$T0;  LIM=5 ;;
    esac
    [ -f "$SRC" ] || continue
    PEND="$M/cells_${TASK}_${stage}_pending.txt"
    $PY "$SCR/cells_pending.py" "$SRC" "$TASK" "$LIM" > "$PEND"
    n=$(wc -l < "$PEND")
    echo "[prodq] $(date) task=$TASK stage=$stage pending=$n server=$SRV"
    if [ "$n" -gt 0 ]; then
      bash "$SCR/run_tko_batch_srv.sh" "$GPU" "$TASK" "$L" "$PEND" "$SRV"
      echo "[prodq] $(date) task=$TASK stage=$stage batch exit rc=$?"
      got=1
      break
    fi
  done
  [ "$got" -eq 0 ] && { echo "[prodq] $(date) task=$TASK idle, sleep 180"; sleep 180; }
  sleep 20
done
