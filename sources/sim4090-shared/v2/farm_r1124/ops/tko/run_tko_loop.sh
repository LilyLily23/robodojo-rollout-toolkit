#!/bin/bash
# serial per-cell takeover loop (single-cell mode: the historically proven path).
# run_tko_loop.sh <gpu> <port> <task> <L> <cells_file> [max_cells]
set -uo pipefail
GPU=${1:?}; PORT=${2:?}; TASK=${3:?}; LTASK=${4:?}; CELLS=${5:?}; MAXC=${6:-99}
OPS=/mnt/public/hhx/Sim/v2/farm_r1124/ops/tko
OUT=/mnt/public/hhx/Sim/v2/farm_r1124/tko
LOG=/mnt/public/hhx/Sim/v2/farm_r1124/logs
mkdir -p "$LOG"
LOGF=$LOG/loop_${TASK}_g${GPU}_p${PORT}.log
n=0
echo "[loop $(date -Is)] START gpu=$GPU port=$PORT task=$TASK L=$LTASK cells=$CELLS max=$MAXC" >> "$LOGF"
while IFS=$'\t' read -r sel lay tt traj obj step tag; do
  [ -z "${sel:-}" ] && continue
  [ "${sel:0:1}" = "#" ] && continue
  d="$OUT/${tag:-}/$TASK/selector$sel/layout$lay/t$tt"
  if [ -f "$d/best_of_3.json" ]; then echo "[loop] SKIP done $d" >> "$LOGF"; continue; fi
  n=$((n+1))
  [ "$n" -gt "$MAXC" ] && break
  echo "[loop $(date -Is)] CELL $n $TASK s$sel l$lay t=$tt step=$step" >> "$LOGF"
  RD_TKO_CAPTURE=1 bash "$OPS/run_tko_one.sh" "$GPU" "$PORT" "$TASK" "$sel" "$lay" "$tt" "$LTASK" \
      "$traj" "$obj" "$step" >> "$LOGF" 2>&1
  echo "[loop $(date -Is)] CELLDONE $n rc=$?" >> "$LOGF"
done < "$CELLS"
echo "[loop $(date -Is)] DONE n=$n" >> "$LOGF"
