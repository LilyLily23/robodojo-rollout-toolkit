#!/bin/bash
# serial snapshot-only re-renders for every job in jobs.json on one GPU.
# run_snap_all.sh <gpu> <jobs.json> <outroot> [max]
set -uo pipefail
GPU=${1:?}; JOBS=${2:?}; OUTROOT=${3:?}; MAXC=${4:-99}
OPS=/mnt/public/hhx/Sim/v2/farm_r1124/ops/tko
mkdir -p "$OUTROOT/logs"
LOGF=$OUTROOT/logs/snapall_g${GPU}.log
n=0
echo "[snapall $(date -Is)] START gpu=$GPU jobs=$JOBS" >> "$LOGF"
mapfile -t STEMS < <(/mnt/public/cwy/robodojo-x1pro/env/bin/python -c "
import json,sys
for j in json.load(open('$JOBS')): print(j['stem'])" )
for stem in "${STEMS[@]}"; do
  n=$((n+1)); [ "$n" -gt "$MAXC" ] && break
  read -r task sel lay tt step traj man snap suf <<< "$(/mnt/public/cwy/robodojo-x1pro/env/bin/python -c "
import json,sys,os
j=[x for x in json.load(open('$JOBS')) if x['stem']=='$stem'][0]
row=[l.rstrip(chr(10)).split(chr(9)) for l in open(j['cells'])][0]
print(j['task'], row[0], row[1], row[2], row[5], row[3], j['manifest'], j['snap'], j['suffix'])")"
  FR=/mnt/public/hhx/Sim/v2/farm_r1124
  case "$traj" in /*) ;; *) traj="$FR/$traj";; esac
  case "$man" in /*) ;; *) man="$FR/$man";; esac
  echo "[snapall $(date -Is)] CELL $n $stem" >> "$LOGF"
  bash "$OPS/run_snap_one.sh" "$GPU" "$task" "$sel" "$lay" "$tt" "$( [ "$task" = fold_clothes ] && echo 500 || echo 400 )" \
     "$snap" "$suf" "$step" "$OUTROOT/$stem" "$traj" "$man" >> "$LOGF" 2>&1
  echo "[snapall $(date -Is)] CELLDONE $n rc=$?" >> "$LOGF"
done
echo "[snapall $(date -Is)] DONE n=$n" >> "$LOGF"
