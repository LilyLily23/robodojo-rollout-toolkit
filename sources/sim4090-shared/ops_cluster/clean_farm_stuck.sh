#!/bin/bash
# Precise cleanup of stuck farm procs/wrappers (patterns inside file to avoid self-match).
set -uo pipefail
L=/opt/rd_home/logs
exec >> "$L/clean_farm_stuck.log" 2>&1
echo "=== clean_farm_stuck $(date +%F_%T) ==="
for pid in $(pgrep -f "farm_rollout\.py" 2>/dev/null); do [ "$pid" = "$$" ] && continue; echo "kill rollout $pid"; kill -9 "$pid" 2>/dev/null; done
for pid in $(pgrep -f "w_farm_node2\.sh" 2>/dev/null); do [ "$pid" = "$$" ] && continue; echo "kill wrapper $pid"; kill -9 "$pid" 2>/dev/null; done
sleep 2
echo "remaining_rollout=$(pgrep -fc 'farm_rollout\.py' 2>/dev/null || echo 0) remaining_wrapper=$(pgrep -fc 'w_farm_node2\.sh' 2>/dev/null || echo 0)"
: > "$L/v2_farm_fold_clothes.log"
echo "log_truncated"
echo "load=$(cut -d' ' -f1-3 /proc/loadavg)"
cat /proc/pressure/io | tr '\n' ' '; echo
