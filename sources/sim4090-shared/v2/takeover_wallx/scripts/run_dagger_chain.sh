#!/bin/bash
# Crash-retry wrapper around run_dagger_batch.sh; skips finished cells via claim.
# Usage: run_dagger_chain.sh <gpu> <task> <L> <cells_file> <server> <out_root>
set -uo pipefail
GPU=${1:?}; TASK=${2:?}; L=${3:?}; CELLS=${4:?}; SRV=${5:?}; OUT=${6:?}
S=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
PY=/mnt/public/cwy/robodojo-x1pro/env/bin/python
for try in $(seq 1 12); do
  bash $S/run_dagger_batch.sh "$GPU" "$TASK" "$L" "$CELLS" "$SRV" "$OUT"
  rc=$?
  p=$($PY $S/cells_pending.py "$CELLS" "$TASK" 0 "$OUT" | wc -l)
  echo "[dagger_chain] $(date) try=$try exit=$rc pending=$p"
  [ "$p" -eq 0 ] && break
  sleep 15
done
echo "[dagger_chain] DONE $(date)"
