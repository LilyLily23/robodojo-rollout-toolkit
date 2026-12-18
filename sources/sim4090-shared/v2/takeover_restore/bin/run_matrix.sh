#!/bin/bash
# run_matrix.sh <gpu> <port> [chain_file]
# Walks a TASK|L|CELLS_FILE chain, one Isaac process per task segment so the env
# build is amortised across that task's cells.  Each segment is the same
# approach-A restore driver; a per-cell failure does not abort the segment.
set -uo pipefail
GPU=${1:?gpu}; PORT=${2:?port}
CHAIN=${3:-/mnt/public/hhx/Sim/v2/takeover_restore/cells/matrix20/chain.txt}
RST=/mnt/public/hhx/Sim/v2/takeover_restore
LOG=$RST/logs
mkdir -p "$LOG"
BAD=0
while IFS='|' read -r TASK LTASK CF; do
  [ -z "${TASK:-}" ] && continue
  N=$(wc -l < "$CF" 2>/dev/null || echo 0)
  echo "[matrix $(date -Is)] SEGSTART $TASK L=$LTASK n=$N"
  RD_TASK="$TASK" RD_L="$LTASK" RD_RESTORE_MODE=full \
    bash "$RST/bin/run_restore.sh" "$GPU" "$PORT" "$CF" \
    >> "$LOG/matrix_${TASK}_g${GPU}.log" 2>&1
  rc=$?
  echo "[matrix $(date -Is)] SEGEND $TASK rc=$rc"
  [ "$rc" -ne 0 ] && BAD=$((BAD+1))
done < "$CHAIN"
echo "[matrix $(date -Is)] CHAIN_DONE bad=$BAD"
