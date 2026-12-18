#!/bin/bash
# Fold takeover lane (single-cell mode) with the garment fix + capture on.
# tko_lane.sh <gpu> <port> <cells6> <tag> [min_free_mib]
set -uo pipefail
GPU=${1:?}; PORT=${2:?}; CELLS=${3:?}; TAG=${4:?}; MINFREE=${5:-9500}
OPS=/mnt/public/hhx/Sim/v2/farm_r1124/ops/tko
LOG=/mnt/public/hhx/Sim/v2/farm_r1124/logs
OUT=/mnt/public/hhx/Sim/v2/farm_r1124/tko
mkdir -p "$LOG"
LOGF=$LOG/tkolane_${TAG}_g${GPU}.log
TIM=$LOG/tkotiming_${TAG}.tsv
: > "$TIM"
# THE TWO FLAGS: capture must be on, and the garment matcher must be positional.
export RD_TKO_CAPTURE=1
export RD_TKO_GARMENT_MATCH=order
export RD_TKO_SKIP_DONE=0                 # re-run includes cells that already have best_of_3
export RD_TKO_CAPTURE_CHECK4=${RD_TKO_CAPTURE_CHECK4:-1}
echo "[tkolane $(date -Is)] START gpu=$GPU port=$PORT tag=$TAG cells=$CELLS" >> "$LOGF"
echo "[tkolane] parent env: $(env | grep -E '^RD_TKO_(CAPTURE|GARMENT_MATCH|SKIP_DONE)=' | sort | tr '\n' ' ')" >> "$LOGF"
# /mnt/public is a network FS: a cells file written on the other node can still
# read as empty here for a minute (measured: 3 lanes exited n=0 at 18:22:56 and
# the same files were readable at 18:24:37). Wait for visibility instead of
# silently doing nothing.
for _ in $(seq 1 12); do
  [ -s "$CELLS" ] && break
  echo "[tkolane $(date -Is)] cells not visible yet: $CELLS -> wait 15s" >> "$LOGF"
  sleep 15
done
if [ ! -s "$CELLS" ]; then echo "[tkolane] FATAL cells file empty/invisible: $CELLS" >> "$LOGF"; exit 2; fi
echo "[tkolane $(date -Is)] cells visible: $(wc -l < "$CELLS") rows" >> "$LOGF"
n=0
while IFS=$'\t' read -r SEL LAY TT TRAJ OBJ STEP; do
  [ -z "${SEL:-}" ] && continue
  [ "${SEL:0:1}" = "#" ] && continue
  d="$OUT/fold_clothes/selector$SEL/layout$LAY/t$TT"
  n=$((n+1))
  ok=0; FREE=0
  for _ in $(seq 1 180); do
    FREE=$(nvidia-smi --id="$GPU" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
    if [ -n "${FREE:-}" ] && [ "$FREE" -ge "$MINFREE" ]; then ok=1; break; fi
    sleep 10
  done
  if [ "$ok" != 1 ]; then
    echo "[tkolane $(date -Is)] GATEFAIL gpu$GPU free=$FREE skip s$SEL l$LAY t$TT" >> "$LOGF"
    continue
  fi
  echo "[tkolane $(date -Is)] CELL $n s$SEL l$LAY t=$TT step=$STEP free=${FREE}MiB" >> "$LOGF"
  t0=$(date +%s)
  bash "$OPS/run_tko_one.sh" "$GPU" "$PORT" fold_clothes "$SEL" "$LAY" "$TT" 500 \
      "$TRAJ" "$OBJ" "$STEP" >> "$LOGF" 2>&1
  rc=$?
  t1=$(date +%s); dt=$((t1-t0))
  npz=$(ls "$d"/attempt*_objstate_takeover.npz 2>/dev/null | wc -l)
  status=$(python3 -c "
import json,glob,sys
f=sorted(glob.glob('$d/attempt*_capture_checks.json'))
print('none' if not f else (json.load(open(f[-1])).get('summary',{}).get('capture_status','?')))
" 2>/dev/null)
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$SEL" "$LAY" "$TT" "$rc" "$dt" "$npz" "$status" "$(date -Is)" >> "$TIM"
  echo "[tkolane $(date -Is)] CELLDONE $n rc=$rc dt=${dt}s npz=$npz cap=$status" >> "$LOGF"
done < "$CELLS"
echo "[tkolane $(date -Is)] DONE n=$n" >> "$LOGF"
