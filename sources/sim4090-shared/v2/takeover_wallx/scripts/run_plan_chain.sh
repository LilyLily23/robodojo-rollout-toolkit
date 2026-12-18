#!/bin/bash
# One client, sequential cells files (plan p0->p1->p2), crash-retry per file.
# Usage: run_plan_chain.sh <gpu> <task> <L> <server> <cells_file> [cells_file ...]
set -uo pipefail
GPU=${1:?}; TASK=${2:?}; L=${3:?}; SRV=${4:?}; shift 4
S=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
PY=/mnt/public/cwy/robodojo-x1pro/env/bin/python
for f in "$@"; do
  echo "[chain] $(date) start $f"
  for try in $(seq 1 12); do
    bash $S/run_tko_batch_srv.sh "$GPU" "$TASK" "$L" "$f" "$SRV"
    rc=$?
    p=$($PY $S/cells_pending.py "$f" "$TASK" | wc -l)
    echo "[chain] $(date) $f exit=$rc pending=$p"
    [ "$p" -eq 0 ] && break
    sleep 15
  done
done
echo "[chain] ALLDONE $(date)"
