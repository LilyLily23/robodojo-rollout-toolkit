#!/bin/bash
# Detach one capture cell (setsid+nohup happens HERE, never inline in an ssh call).
# usage: launch_capture.sh <gpu> <task> <selector> <layout> <t> <switch_step> <L> <pass> <tag>
set -uo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
out=/mnt/public/hhx/Sim/v2/_tko_capture/out/cap_off
mkdir -p "$out/logs"
setsid nohup bash "$here/run_capture_off.sh" "$@" >> "$out/logs/launch.log" 2>&1 < /dev/null &
echo "$(date -Is) launch gpu=$1 task=$2 sel=$3 lay=$4 t=$5 sw=$6 pid=$! tag=$9" | tee -a "$out/logs/launch.log"
