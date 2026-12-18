#!/bin/bash
# extra it tunnels for sb->it conversion: 7216->6022, 7217->6024 (one ssh per port)
set -uo pipefail
HOST=113.56.214.18; SSH_PORT=41275; LOG=/mnt/public/hhx/Sim/logs
mkdir -p "$LOG"
ensure(){ local lp=$1 rp=$2 code
  code=$(curl -s -m 5 -o /dev/null -w "%{http_code}" "http://127.0.0.1:${lp}/" 2>/dev/null)
  [ "$code" = "426" ] && { echo "tunnel ${lp}->${rp} ok"; return 0; }
  setsid nohup ssh -N -p "$SSH_PORT" -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes -o StrictHostKeyChecking=no -L "${lp}:localhost:${rp}" root@"$HOST" >> "$LOG/tunnel_${lp}.log" 2>&1 < /dev/null &
  sleep 2
  echo "tunnel ${lp}->${rp} health=$(curl -s -m 5 -o /dev/null -w "%{http_code}" http://127.0.0.1:${lp}/ 2>/dev/null)"
}
ensure 7216 6022
ensure 7217 6024
