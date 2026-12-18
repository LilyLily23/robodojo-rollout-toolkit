#!/bin/bash
set -uo pipefail
GPU=${1:?}; STEM=${2:?}; ROOT_OUT=${3:?}
OPS=/mnt/public/hhx/Sim/v2/farm_r1124/ops/tko
mkdir -p "$ROOT_OUT/logs"
setsid nohup bash "$OPS/run_snap_rr_r1124.sh" "$GPU" "$STEM" "$ROOT_OUT" \
  >> "$ROOT_OUT/logs/${STEM}.log" 2>&1 < /dev/null &
echo "launched snaprr pid=$! gpu=$GPU stem=$STEM"
