#!/bin/bash
# Restart stuck Pi_05 6011 on gpu7 (local ckpt), leave farm worker running (it retries connect).
set -uo pipefail
L=/opt/rd_home/logs
LOG=$L/restart_pi05_g7.log
exec >> "$LOG" 2>&1
echo "=== restart_pi05_g7 $(date +%F_%T) ==="
for pid in $(pgrep -f "setup_policy_server\.py" 2>/dev/null); do [ "$pid" = "$$" ] && continue; echo "kill pi05 $pid"; kill -9 "$pid" 2>/dev/null; done
sleep 3
: > "$L/pi05_local_6011_g7.log"
setsid nohup env XLA_MEM_FRACTION=0.7 PI05_CKPT=/opt/pi05_ckpt_local/RoboDojo-sim-arx_x5-joint-0 \
  bash /mnt/public/hhx/Sim/pi05_start.sh 7 6011 stack_bowls "$L/pi05_local_6011_g7.log" \
  > "$L/pi05_start_6011_g7.out" 2>&1 < /dev/null &
echo "launched pi05 gpu7"
sleep 8
pgrep -af "setup_policy_server\.py" | grep -v pgrep | cut -c1-110
echo "load=$(cut -d' ' -f1-3 /proc/loadavg)"
