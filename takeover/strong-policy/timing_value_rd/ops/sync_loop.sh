#!/bin/bash
# sync_loop.sh -- keep the local mirror of farm/pilot/takeover fresh (2026-10-28).
#
# Runs ops/sync_farm.sh --takeover (cluster -> local, never overwriting local
# files) plus a farm/pilot union pull every SYNC_EVERY seconds. This keeps:
#   * the seed universe identical on both machines (cell ownership assumption),
#   * the local tree usable for the merged audit/report without manual pulls.
#
# The cluster is the production tree for node1/node2; the local tree keeps its
# own cells and receives the cluster cells as read-only mirrors.
#
# Usage: sync_loop.sh [interval_seconds]   (default 1800)
set -uo pipefail
L=/media/star/Work/Sim/timing_value_rd
INT=${1:-1800}
while true; do
  bash "$L/ops/sync_farm.sh" --pull-only >/dev/null 2>&1
  # NOTE (2026-10-29 00:15): takeover must NOT be pulled into the local
  # production tree -- tar --skip-old-files merges cluster files INTO existing
  # local cell dirs (file-level, not cell-level) and creates hybrid cells.
  # Cluster takeover is read through audit/cluster_mirror/ instead.
  # bash "$L/ops/sync_farm.sh" --takeover >/dev/null 2>&1
  echo "$(date +%H:%M:%S) sync_loop pass done" >> "$L/logs/sync_loop.log"
  sleep "$INT"
done
