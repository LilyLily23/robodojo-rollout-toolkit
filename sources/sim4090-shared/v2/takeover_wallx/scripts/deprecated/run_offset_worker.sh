#!/bin/bash
# usage: run_offset_worker.sh <gpu> <config_file>   (config lines: <offset> <task>)
S=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
M=/mnt/public/hhx/Sim/v2/takeover_wallx
MED=/mnt/public/hhx/Sim/rd_media_offset/wallx
ROOT=/mnt/public/hhx/Sim/v2/offset_exp/wallx
GPU=$1; CFG=$2
while read -r off task cellsf; do
  [ -z "$off" ] && continue
  CELLS=${cellsf:-$ROOT/cells_${off}_${task}.txt}
  L=500; SRV=6029
  if [ "$task" = "pour_liquid_into_cup" ]; then L=400; SRV=6027; fi
  OUT=$ROOT/$off
  echo "[offset-worker gpu$GPU] $(date) start $off $task -> $OUT" >> $M/logs/offset_worker_g${GPU}.log
  env RD_DAGGER_MEDIA=$MED WALLX_MAX_ATTEMPTS=1 bash $S/run_dagger_chain.sh "$GPU" "$task" "$L" "$CELLS" "$SRV" "$OUT" >> $M/logs/offset_worker_g${GPU}.log 2>&1
  echo "[offset-worker gpu$GPU] $(date) done $off $task" >> $M/logs/offset_worker_g${GPU}.log
done < "$CFG"
