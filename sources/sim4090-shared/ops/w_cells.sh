#!/bin/bash
# Usage: w_cells.sh <gpu> <task> <port> <layouts...>
# One worker = one contiguous layout range, full T grid, resume-aware, prints
# per-cell timing. Simpler than sharding math: assignment is explicit.
GPU=$1; TASK=$2; PORT=$3; shift 3
LAYOUTS="$*"
B=/mnt/public/cwy/robodojo-x1pro
ROOT=/mnt/public/hhx/Sim
export RD_ROOT_DATA=$ROOT
export T_ORDER="${T_ORDER:-0 0.15 0.3 0.5 0.7 0.9}"
export PYTHON=$B/env/bin/python

L=$(RD_ROOT_DATA=$ROOT $PYTHON - "$TASK" <<'PY'
import json, sys, glob, os
task = sys.argv[1]; best = 0
for root in ("/mnt/public/hhx/Sim/farm", "/mnt/public/hhx/Sim/pilot"):
    for f in glob.glob(os.path.join(root, task, "**", "episode.json"), recursive=True):
        best = max(best, json.load(open(f)).get("steps", 0))
print(best)
PY
)
echo "[wk] $TASK port=$PORT L=$L layouts=[$LAYOUTS] T=$T_ORDER host=$(hostname)"

for LAY in $LAYOUTS; do
  TRAJ=""
  for root in "$ROOT/farm" "$ROOT/pilot"; do
    [ -f "$root/$TASK/selector0/layout$LAY/traj.npz" ] && TRAJ="$root/$TASK/selector0/layout$LAY/traj.npz" && break
  done
  if [ -z "$TRAJ" ]; then echo "[wk] $TASK l$LAY no seed yet, skip"; continue; fi
  for T in $T_ORDER; do
    TF=$($PYTHON -c "print('%g' % $T)")
    D="$ROOT/takeover/$TASK/selector0/layout$LAY/t$TF"
    if [ -f "$D/best_of_3.json" ]; then continue; fi
    echo "[cell] $TASK l$LAY t$T START $(date +%H:%M:%S)"
    T0=$(date +%s)
    timeout 5400 $PYTHON takeover_rollout.py --task "$TASK" --selector 0 --layout "$LAY" \
      --traj "$TRAJ" --t "$T" --L "$L" --server "$PORT" \
      --out "$ROOT/takeover" --headless --enable_cameras 2>&1 \
      | tee -a "$ROOT/logs/raw_${TASK}_cpu$(hostname | tail -c 3).log" | grep -a "\[tko\]" | tail -2
    echo "[cell] $TASK l$LAY t$T END $(( $(date +%s) - T0 ))s $(date +%H:%M:%S)"
  done
done
echo "[wk] $TASK port=$PORT ALL DONE $(date +%H:%M:%S)"
