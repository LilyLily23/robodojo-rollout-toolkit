#!/bin/bash
# Launch fold E clients on node2. Usage: launch_foldE_node2.sh <gpu> <port> [smoke]
set -uo pipefail
GPU=${1:?}; PORT=${2:?}; TAG=${3:-}
S=/mnt/public/hhx/Sim/v2/takeover_wallx/scripts
CELLS=/mnt/public/hhx/Sim/v2/dagger_v1/wallx_flora/cells_fold_clothes_E.txt
OUT=/mnt/public/hhx/Sim/v2/dagger_v1/wallx_flora
MED=/mnt/public/hhx/Sim/rd_media_dagger/wallx_flora
LOG=/tmp/wallx_foldE_node2_gpu${GPU}${TAG}.log
setsid nohup env \
  RD_DAGGER_MEDIA=$MED \
  WALLX_MAX_ATTEMPTS=3 \
  HOME=/tmp/rd_wallx_home_node2_gpu${GPU}${TAG} \
  ROBODOJO_VIDEO_FINALIZE_TIMEOUT=120 \
  bash $S/run_dagger_chain.sh "$GPU" fold_clothes 509 "$CELLS" "$PORT" "$OUT" > "$LOG" 2>&1 < /dev/null &
echo "launched gpu=$GPU port=$PORT log=$LOG"
