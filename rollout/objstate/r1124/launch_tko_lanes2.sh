#!/bin/bash
# launch_tko_lanes2.sh <port> <gpu:tag> ...  (mode-aware single-cell fold takeover lanes)
set -uo pipefail
FIX=/mnt/public/hhx/Sim/v2/_r1124_fix
PORT=${1:?}; shift
mkdir -p /mnt/public/hhx/Sim/v2/farm_r1124/logs
for spec in "$@"; do
  g=${spec%%:*}; tag=${spec##*:}
  setsid nohup bash "$FIX/tko_lane2.sh" "$g" "$PORT" "$FIX/foldplan2/$tag.cells" "$tag" \
    >> /mnt/public/hhx/Sim/v2/farm_r1124/logs/tkolane_boot2_${tag}.log 2>&1 < /dev/null &
  echo "launched fold-tko2 tag=$tag gpu=$g port=$PORT pid=$!"
done
