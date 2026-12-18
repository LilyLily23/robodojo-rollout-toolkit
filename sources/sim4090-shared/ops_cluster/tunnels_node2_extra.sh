#!/bin/bash
# Extra per-worker tunnels on node2 (one ssh per port; avoids HOL blocking).
#   7213->6026 (it#3), 7214->6025 (sb#2), 7215->6026 (it#4)
set -uo pipefail
HOST=113.56.214.18; SSH_PORT=41275
LOG=/mnt/public/hhx/Sim/logs
mkdir -p "$LOG"
ensure() {
  local lp=$1 rp=$2 code
  code=$(curl -s -m 5 -o /dev/null -w "%{http_code}" "http://127.0.0.1:${lp}/" 2>/dev/null)
  [ "$code" = "426" ] && { echo "tunnel ${lp}->${rp} ok (426)"; return 0; }
  if ss -tln 2>/dev/null | grep -q "127.0.0.1:${lp} "; then echo "tunnel ${lp} listener exists but health=$code -> rebuild"; fi
  setsid nohup ssh -N -p "$SSH_PORT" -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
    -o ExitOnForwardFailure=yes -o StrictHostKeyChecking=no \
    -L "${lp}:localhost:${rp}" root@"$HOST" >> "$LOG/tunnel_${lp}.log" 2>&1 < /dev/null &
  sleep 2
  code=$(curl -s -m 5 -o /dev/null -w "%{http_code}" "http://127.0.0.1:${lp}/" 2>/dev/null)
  echo "tunnel ${lp}->${rp} built health=$code"
}
ensure 7213 6026
ensure 7214 6025
ensure 7215 6026
