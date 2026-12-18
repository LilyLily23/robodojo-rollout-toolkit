#!/bin/bash
# Background janitor: periodically trim shared Kit crash artifacts so a single
# crash (on either node) cannot snowball into "every new Isaac startup SIGSEGVs".
set -uo pipefail
LOG=/opt/rd_home/logs/kit_janitor.log
mkdir -p /opt/rd_home/logs
while true; do
  bash /mnt/public/hhx/Sim/ops_cluster/purge_kit_state.sh >/dev/null 2>&1
  printf '%s janitor ok\n' "$(date +%H:%M:%S)" >> "$LOG"
  sleep 60
done
