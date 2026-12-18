#!/bin/bash
set -uo pipefail
OPS=/mnt/public/hhx/Sim/v2/farm_r1124/ops
setsid nohup bash "$OPS/keep_farm.sh" "$@" >> /mnt/public/hhx/Sim/v2/farm_r1124/logs/keeper_boot.log 2>&1 < /dev/null &
echo "launched keeper pid=$! lanes=$*"
