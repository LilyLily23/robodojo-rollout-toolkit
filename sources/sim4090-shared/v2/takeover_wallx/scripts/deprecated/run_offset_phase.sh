#!/bin/bash
# Offset experiment launcher (a1-only). usage: run_offset_phase.sh <gpu> <offset> <task> <cells_file> [server]
S=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
M=/mnt/public/hhx/Sim/v2/takeover_wallx
MED=/mnt/public/hhx/Sim/rd_media_offset/wallx
OUTROOT=/mnt/public/hhx/Sim/v2/offset_exp/wallx/$2
GPU=$1; OFF=$2; TASK=$3; CELLS=$4
SRV=${5:-6029}
[ "$TASK" = "pour_liquid_into_cup" ] && SRV=${5:-6027}
L=500; [ "$TASK" = "pour_liquid_into_cup" ] && L=400
setsid nohup env RD_DAGGER_MEDIA=$MED WALLX_MAX_ATTEMPTS=1 bash $S/run_dagger_chain.sh "$GPU" "$TASK" "$L" "$CELLS" "$SRV" "$OUTROOT" > $M/logs/dagger_offset_${OFF}_${TASK}_g${GPU}.log 2>&1 < /dev/null &
echo "[offset] gpu$GPU off=$OFF task=$TASK srv=$SRV cells=$CELLS -> $OUTROOT"
