#!/bin/bash
# tunnel_supervisor.sh -- keep local forwarding ports alive.
# Tunnels kept dying mid-session; this loop recreates any missing listener.
SSH="/usr/bin/ssh -N -p 41275 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes -o StrictHostKeyChecking=no"
ARGS="-L 7101:localhost:6021 -L 7102:localhost:6022 -L 7103:localhost:6023 -L 7104:localhost:6024 -L 7105:localhost:6011"
LOG=/media/star/Work/Sim/timing_value_rd/logs/tunnel_sup.log
while true; do
  if ! ss -tln 2>/dev/null | grep -q ":7101 "; then
    echo "$(date +%H:%M:%S) restarting tunnels" >> "$LOG"
    pkill -9 -f "7101:localhost:6021" 2>/dev/null
    sleep 1
    setsid nohup $SSH $ARGS root@113.56.214.18 >> "$LOG" 2>&1 < /dev/null &
  fi
  sleep 20
done
