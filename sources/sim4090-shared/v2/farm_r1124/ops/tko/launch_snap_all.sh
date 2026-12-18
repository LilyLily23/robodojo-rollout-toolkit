#!/bin/bash
set -uo pipefail
GPU=${1:?}; JOBS=${2:?}; OUTROOT=${3:?}; MAXC=${4:-99}
OPS=/mnt/public/hhx/Sim/v2/farm_r1124/ops/tko
setsid nohup bash "$OPS/run_snap_all.sh" "$GPU" "$JOBS" "$OUTROOT" "$MAXC" \
  >> "$OUTROOT/logs/snapall_boot_g${GPU}.log" 2>&1 < /dev/null &
echo "launched snapall pid=$! gpu=$GPU"
