#!/bin/bash
# Stop kit_janitor (shared-cache purge every 60s suspected of causing Isaac SIGSEGV) and (re)start WallX worker1.
set -uo pipefail
L=/opt/rd_home/logs
exec >> "$L/stop_janitor_start_wallx.log" 2>&1
echo "=== $(date +%F_%T) ==="
for pid in $(pgrep -f "kit_janitor\.sh" 2>/dev/null); do [ "$pid" = "$$" ] && continue; echo "kill janitor $pid"; kill -TERM "$pid" 2>/dev/null; done
sleep 2
echo "janitor_left=$(pgrep -fc 'kit_janitor\.sh' 2>/dev/null || echo 0)"
mkdir -p /opt/rd_media_wallx/prod /mnt/public/hhx/Sim/v2/takeover_wallx/logs
setsid nohup bash /mnt/public/hhx/Sim/v2/takeover_wallx/scripts/eval_wallx_batch.sh 4 fold_clothes 2 100 7241 prod > "$L/wallx_g4_fold_sel2.log" 2>&1 < /dev/null &
sleep 10
echo "=== procs ==="; pgrep -af "eval_client/main\.py|eval_wallx_batch" | cut -c1-110
echo "load=$(cut -d' ' -f1-3 /proc/loadavg)"
