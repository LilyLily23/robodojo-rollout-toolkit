#!/bin/bash
# Stop node2 local farm (wrapper + rollout) and the farm_meta_sync daemon; keep Pi_05 6011 and WallX as-is.
set -uo pipefail
L=/opt/rd_home/logs
exec >> "$L/stop_node2_farm.log" 2>&1
echo "=== stop_node2_farm $(date +%F_%T) ==="
for pid in $(pgrep -f "w_farm_node2\.sh" 2>/dev/null); do [ "$pid" = "$$" ] && continue; echo "kill wrapper $pid"; kill -9 "$pid" 2>/dev/null; done
for pid in $(pgrep -f "farm_rollout\.py" 2>/dev/null); do [ "$pid" = "$$" ] && continue; echo "kill rollout $pid"; kill -9 "$pid" 2>/dev/null; done
for pid in $(pgrep -f "farm_meta_sync\.sh" 2>/dev/null); do [ "$pid" = "$$" ] && continue; echo "kill sync $pid"; kill -9 "$pid" 2>/dev/null; done
sleep 2
echo "farm_left=$(pgrep -fc 'farm_rollout\.py' 2>/dev/null || echo 0) wrapper_left=$(pgrep -fc 'w_farm_node2\.sh' 2>/dev/null || echo 0) sync_left=$(pgrep -fc 'farm_meta_sync\.sh' 2>/dev/null || echo 0)"
echo "pi05_6011=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:6011/)"
echo "wallx_proc=$(pgrep -fc 'eval_client/main\.py' 2>/dev/null || echo 0)"
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader
echo "load=$(cut -d' ' -f1-3 /proc/loadavg)"
