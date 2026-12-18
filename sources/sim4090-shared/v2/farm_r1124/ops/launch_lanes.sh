#!/bin/bash
# launch_lanes.sh <gpu:tag> ...  -> detach one single-cell farm lane per GPU
set -uo pipefail
OPS=/mnt/public/hhx/Sim/v2/farm_r1124/ops
mkdir -p /mnt/public/hhx/Sim/v2/farm_r1124/logs
for spec in "$@"; do
  g=${spec%%:*}; tag=${spec##*:}
  setsid nohup bash "$OPS/farm_lane.sh" "$g" 6410 "$tag" >> /mnt/public/hhx/Sim/v2/farm_r1124/logs/lane_boot_${tag}.log 2>&1 < /dev/null &
  echo "launched tag=$tag gpu=$g pid=$!"
done
