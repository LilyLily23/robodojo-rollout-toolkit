#!/bin/bash
# Cluster-side tunnel supervisor: keep forwarding ports to A100 alive.
SSH="/usr/bin/ssh -N -p 41275 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes -o StrictHostKeyChecking=no"
ARGS="-L 7201:localhost:6021 -L 7202:localhost:6022 -L 7203:localhost:6023 -L 7204:localhost:6024 -L 7205:localhost:6011"
LOG=/mnt/public/hhx/Sim/logs/tunnel_sup_$(hostname | cut -c1-12).log
while true; do
  if ! ss -tln 2>/dev/null | grep -q ":7201 "; then
    echo "$(date +%H:%M:%S) restarting cluster tunnels" >> "$LOG"
    pkill -9 -f "7201:localhost:6021" 2>/dev/null
    sleep 1
    setsid nohup $SSH $ARGS root@113.56.214.18 >> "$LOG" 2>&1 < /dev/null &
  fi
  sleep 20
done
