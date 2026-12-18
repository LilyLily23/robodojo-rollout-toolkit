#!/bin/bash
# Retry wrapper: restart batch on crash; claim-based resume skips finished cells.
# Usage: run_takeover_wallx_batch_retry.sh <gpu> <task> <L> <cells_file>
set -uo pipefail
GPU=${1:?}; TASK=${2:?}; L=${3:?}; CELLS=${4:?}
SCR=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
MAX_RESTARTS=${MAX_RESTARTS:-20}
for i in $(seq 1 "$MAX_RESTARTS"); do
  echo "[retry] attempt $i start $(date)"
  bash "$SCR/run_takeover_wallx_batch.sh" "$GPU" "$TASK" "$L" "$CELLS"
  rc=$?
  echo "[retry] attempt $i exit rc=$rc $(date)"
  if [ "$rc" -eq 0 ]; then echo "[retry] clean exit"; exit 0; fi
  sleep 15
done
echo "[retry] gave up after $MAX_RESTARTS attempts"; exit 1
