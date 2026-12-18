#!/bin/bash
# Launch one detached lane per (gpu, queue) pair. setsid happens INSIDE this file,
# never on an ssh command line. usage: launch_mine.sh <host> <outroot> <gpu:queue>...
set -uo pipefail
stage=/mnt/public/hhx/Sim/v2/_verdict_eval
camp=/mnt/public/hhx/Sim/v2/_replay_campaign
host=${1:?host}; out=${2:?out}; shift 2
mkdir -p "$out/logs" "$out/claims"
for pair in "$@"; do
  g=${pair%%:*}; q=${pair#*:}
  setsid nohup bash "$stage/run_lane.sh" "$host" "$g" "$camp/$q" "$out" \
      --estimate-fluid-velocity --refresh-surface \
      >> "$out/logs/lane_g${g}.out" 2>&1 < /dev/null &
  echo "$(date -Is) launched host=$host gpu=$g queue=$q pid=$!" >> "$out/logs/launch.log"
  echo "lane $host gpu=$g queue=$q pid=$!"
done
