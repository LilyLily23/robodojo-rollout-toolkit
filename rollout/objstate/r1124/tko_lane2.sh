#!/bin/bash
# Mode-aware single-cell fold takeover lane (one process per cell).
#   tko_lane2.sh <gpu> <port> <cells7> <tag> [max_cells] [min_free_mib]
# cells7 columns: selector, layout, t, traj, objstate, restore_step, mode(full|ro)
#   full -> best-of-3 expert takeover (+capture, verdict)
#   ro   -> RD_TKO_RESTORE_ONLY=1: restore + capture + instrument checks, no rollout
set -uo pipefail
GPU=${1:?}; PORT=${2:?}; CELLS=${3:?}; TAG=${4:?}; MAXC=${5:-9999}; MINFREE=${6:-9500}
OPS=/mnt/public/hhx/Sim/v2/farm_r1124/ops/tko
LOG=/mnt/public/hhx/Sim/v2/farm_r1124/logs
OUT=/mnt/public/hhx/Sim/v2/farm_r1124/tko
mkdir -p "$LOG"
LOGF=$LOG/tkolane_${TAG}_g${GPU}.log
TIM=$LOG/tkotiming_${TAG}.tsv
: > "$TIM"
export RD_TKO_CAPTURE=1
export RD_TKO_GARMENT_MATCH=order
export RD_TKO_SKIP_DONE=0
export RD_TKO_CAPTURE_CHECK4=${RD_TKO_CAPTURE_CHECK4:-1}
echo "[tkolane $(date -Is)] START gpu=$GPU port=$PORT tag=$TAG cells=$CELLS" >> "$LOGF"
echo "[tkolane] parent env: $(env | grep -E '^RD_TKO_(CAPTURE|GARMENT_MATCH|SKIP_DONE)=' | sort | tr '\n' ' ')" >> "$LOGF"
for _ in $(seq 1 12); do
  [ -s "$CELLS" ] && break
  echo "[tkolane $(date -Is)] cells not visible yet: $CELLS -> wait 15s" >> "$LOGF"
  sleep 15
done
if [ ! -s "$CELLS" ]; then echo "[tkolane] FATAL cells file empty/invisible: $CELLS" >> "$LOGF"; exit 2; fi
echo "[tkolane $(date -Is)] cells visible: $(wc -l < "$CELLS") rows" >> "$LOGF"
n=0
while IFS=$'\t' read -r SEL LAY TT TRAJ OBJ STEP MODE; do
  [ -z "${SEL:-}" ] && continue
  [ "${SEL:0:1}" = "#" ] && continue
  MODE=${MODE:-full}
  TDIR=$(python3 -c "print('%g' % float('$TT'))")
  d="$OUT/fold_clothes/selector$SEL/layout$LAY/t$TDIR"
  n=$((n+1))
  [ "$n" -gt "$MAXC" ] && break
  ok=0; FREE=0
  for _ in $(seq 1 180); do
    FREE=$(nvidia-smi --id="$GPU" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
    if [ -n "${FREE:-}" ] && [ "$FREE" -ge "$MINFREE" ]; then ok=1; break; fi
    sleep 10
  done
  if [ "$ok" != 1 ]; then
    echo "[tkolane $(date -Is)] GATEFAIL gpu$GPU free=$FREE skip s$SEL l$LAY t=$TT" >> "$LOGF"
    continue
  fi
  if [ "$MODE" = "ro" ]; then export RD_TKO_RESTORE_ONLY=1; else unset RD_TKO_RESTORE_ONLY || true; fi
  echo "[tkolane $(date -Is)] CELL $n s$SEL l$LAY t=$TT step=$STEP mode=$MODE free=${FREE}MiB" >> "$LOGF"
  t0=$(date +%s)
  bash "$OPS/run_tko_one.sh" "$GPU" "$PORT" fold_clothes "$SEL" "$LAY" "$TT" 500 \
      "$TRAJ" "$OBJ" "$STEP" >> "$LOGF" 2>&1
  t1=$(date +%s); dt=$((t1-t0))
  npz=$(ls "$d"/attempt*_objstate_takeover.npz 2>/dev/null | wc -l)
  status=$(python3 - "$d" <<'PY' 2>/dev/null
import glob, json, sys
fs = sorted(glob.glob(sys.argv[1] + "/attempt*_capture_checks.json"))
print("none" if not fs else json.load(open(fs[-1])).get("summary", {}).get("capture_status", "?"))
PY
)
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$SEL" "$LAY" "$TT" "$MODE" "$dt" "$npz" "$status" "$(date -Is)" "$FREE" >> "$TIM"
  echo "[tkolane $(date -Is)] CELLDONE $n dt=${dt}s npz=$npz cap=$status mode=$MODE" >> "$LOGF"
done < "$CELLS"
echo "[tkolane $(date -Is)] DONE n=$n" >> "$LOGF"
