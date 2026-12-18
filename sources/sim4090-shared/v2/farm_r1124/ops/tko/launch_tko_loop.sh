#!/bin/bash
# detach a per-cell takeover loop: launch_tko_loop.sh <gpu> <port> <task> <L> <cells> [max]
set -uo pipefail
OPS=/mnt/public/hhx/Sim/v2/farm_r1124/ops/tko
GPU=${1:?}; PORT=${2:?}; TASK=${3:?}; LTASK=${4:?}; CELLS=${5:?}; MAXC=${6:-99}
LOG=/mnt/public/hhx/Sim/v2/farm_r1124/logs
mkdir -p "$LOG"
setsid nohup bash "$OPS/run_tko_loop.sh" "$GPU" "$PORT" "$TASK" "$LTASK" "$CELLS" "$MAXC" \
   >> "$LOG/loop_${TASK}_g${GPU}_p${PORT}.boot.log" 2>&1 < /dev/null &
echo "launched loop pid=$! gpu=$GPU port=$PORT task=$TASK cells=$(basename $CELLS) max=$MAXC"
