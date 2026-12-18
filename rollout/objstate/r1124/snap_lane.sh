#!/bin/bash
# Snapshot-only re-render lane (single-cell driver, one job per process).
# snap_lane.sh <gpu> <jobs.json> <outroot> <lane_idx> <nlanes> [max] [min_free_mib]
set -uo pipefail
GPU=${1:?}; JOBS=${2:?}; OUTROOT=${3:?}; LIDX=${4:?}; NLANES=${5:?}
MAXC=${6:-9999}; MINFREE=${7:-9500}
OPS=/mnt/public/hhx/Sim/v2/farm_r1124/ops/tko
LOG=$OUTROOT/logs
mkdir -p "$LOG"
LOGF=$LOG/snaplane_${LIDX}_g${GPU}.log
TIM=$LOG/snaptiming_${LIDX}.tsv
: > "$TIM"
# fold re-render restores the archived garment state in a FRESH process: the
# per-process scene counter differs from the recording process, so the positional
# matcher must be used (same flag as production rollouts).
export RD_TKO_GARMENT_MATCH=order
PY=/mnt/public/cwy/robodojo-x1pro/env/bin/python
mapfile -t ROWS < <($PY -c "
import json
js=json.load(open('$JOBS'))
for i,j in enumerate(js):
    if i % $NLANES != $LIDX: continue
    print('\t'.join([j['stem'], j['task'], str(j['L']), j['cells'], j['manifest'], j['snap'], j['suffix'], str(j['switch_step'])]))
")
echo "[snaplane $(date -Is)] START gpu=$GPU lane=$LIDX/$NLANES jobs=${#ROWS[@]}" >> "$LOGF"
for _ in $(seq 1 12); do [ "${#ROWS[@]}" -gt 0 ] && break; sleep 15; \
  mapfile -t ROWS < <($PY -c "
import json
js=json.load(open('$JOBS'))
for i,j in enumerate(js):
    if i % $NLANES != $LIDX: continue
    print('\t'.join([j['stem'], j['task'], str(j['L']), j['cells'], j['manifest'], j['snap'], j['suffix'], str(j['switch_step'])]))
"); done
n=0
for row in "${ROWS[@]}"; do
  IFS=$'\t' read -r STEM TASK LT CELLSF MAN SNAP SUF SW <<< "$row"
  n=$((n+1)); [ "$n" -gt "$MAXC" ] && break
  # cells file: <sel>\t<lay>\t<t>\t<traj>\t<snap>\t<step>\t<pass>
  read -r SEL LAY TT TRAJ _SNAP2 _STEP PAS < "$CELLSF"
  ok=0; FREE=0
  for _ in $(seq 1 180); do
    FREE=$(nvidia-smi --id="$GPU" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
    if [ -n "${FREE:-}" ] && [ "$FREE" -ge "$MINFREE" ]; then ok=1; break; fi
    sleep 10
  done
  if [ "$ok" != 1 ]; then echo "[snaplane $(date -Is)] GATEFAIL gpu$GPU free=$FREE skip $STEM" >> "$LOGF"; continue; fi
  echo "[snaplane $(date -Is)] JOB $n/${#ROWS[@]} $STEM free=${FREE}MiB" >> "$LOGF"
  t0=$(date +%s)
  bash "$OPS/run_snap_one.sh" "$GPU" "$TASK" "$SEL" "$LAY" "$TT" "$LT" \
       "$SNAP" "$SUF" "$SW" "$OUTROOT/$STEM" "$TRAJ" "$MAN" >> "$LOGF" 2>&1
  rc=$?
  t1=$(date +%s)
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$STEM" "$rc" "$((t1-t0))" "$TASK" "$SEL/$LAY" "$PAS" >> "$TIM"
  echo "[snaplane $(date -Is)] JOBDONE $n $STEM rc=$rc dt=$((t1-t0))s" >> "$LOGF"
done
echo "[snaplane $(date -Is)] DONE n=$n" >> "$LOGF"
