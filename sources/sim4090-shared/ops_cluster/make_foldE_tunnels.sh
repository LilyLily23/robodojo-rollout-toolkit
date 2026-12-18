#!/bin/bash
# Create node2->A100 tunnels for fold E servers 6031/6032 (idempotent).
set -uo pipefail
A=root@113.56.214.18; AP=41275; L=/opt/rd_home/logs
ensure(){ local p=$1
  local code; code=$(curl -m 3 -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$p/ 2>/dev/null)
  [ "$code" = "426" ] && { echo "tunnel $p ok(426)"; return 0; }
  setsid nohup ssh -N -p "$AP" -o ServerAliveInterval=30 -o ServerAliveCountMax=6 -o ExitOnForwardFailure=yes -o StrictHostKeyChecking=no -L "${p}:127.0.0.1:${p}" "$A" >> "$L/tunnel_${p}.log" 2>&1 < /dev/null &
  sleep 2
  echo "tunnel $p built health=$(curl -m 3 -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$p/ 2>/dev/null)"
}
ensure 6031
ensure 6032
echo "listeners:"; ss -tln 2>/dev/null | grep -E ":603[12] "
