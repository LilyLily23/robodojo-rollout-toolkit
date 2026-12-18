#!/bin/bash
# Capture-only pass: restore -> estimated fluid velocity -> 4 ms surface refresh ->
# snapshot_takeover (RD_TKO_CAPTURE), then skip the suffix replay and the encode.
# Uses the forked driver under _replay_campaign/tko (the shared toolchain is untouched).
# usage: launch_cap.sh <host> <outroot> <gpu:queue>...
set -uo pipefail
camp=/mnt/public/hhx/Sim/v2/_replay_campaign
host=${1:?host}; out=${2:?out}; shift 2
mkdir -p "$out/logs" "$out/claims"
export RD_TKO_CAPTURE=1 RD_TKO_CAPTURE_ONLY=1
for pair in "$@"; do
  g=${pair%%:*}; q=${pair#*:}
  setsid nohup bash "$camp/tko/run_lane.sh" "$host" "$g" "$camp/$q" "$out" \
      --estimate-fluid-velocity --refresh-surface \
      >> "$out/logs/lane_g${g}.out" 2>&1 < /dev/null &
  echo "$(date -Is) launched CAPTURE host=$host gpu=$g queue=$q pid=$!" >> "$out/logs/launch.log"
  echo "capture lane $host gpu=$g queue=$q pid=$!"
done
