#!/bin/bash
# node1: five dedicated per-worker ssh tunnels (Lead decision 2026-10-29 00:50)
#   A 7201->6023 sb   C 7204->6023 sb   B 7202->6024 it   D 7206->6024 it   E 7203->6024 it
# Health rule: listener + (426 or existing ESTABLISHED) => leave alone (never kill live WS).
set -uo pipefail
HOST=113.56.214.18; SSH_PORT=41275
MAPS=("7230:6021" "7231:6021" "7232:6022" "7233:6022" "7234:6023" "7235:6023" "7236:6024" "7237:6024" "7238:6025" "7239:6026" "7240:6023")
LOG=/mnt/public/hhx/Sim/logs; mkdir -p "$LOG"
declare -A FAILS=()
ensure_one() {
  local spec=$1 lp rp has est code
  lp=${spec%%:*}; rp=${spec##*:}
  has=$(ss -tln 2>/dev/null | grep -c "127.0.0.1:${lp} ")
  est=$(ss -tn 2>/dev/null | grep -c "127.0.0.1:${lp} ")
  code=$(curl -s -m 8 -o /dev/null -w '%{http_code}' "http://127.0.0.1:${lp}/" 2>/dev/null)
  if [ "$has" -ge 1 ] && { [ "$code" = "426" ] || [ "$est" -ge 1 ]; }; then FAILS[$lp]=0; return 0; fi
  FAILS[$lp]=$(( ${FAILS[$lp]:-0} + 1 ))
  if [ "$has" -ge 1 ] && [ "${FAILS[$lp]}" -lt 4 ]; then return 0; fi
  FAILS[$lp]=0
  pkill -9 -f "ssh -N -p ${SSH_PORT} .*-L ${lp}:localhost:${rp} " 2>/dev/null
  sleep 1
  setsid nohup ssh -N -p "$SSH_PORT" -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
    -o ExitOnForwardFailure=yes -o StrictHostKeyChecking=no \
    -L "${lp}:localhost:${rp}" root@"$HOST" >> "$LOG/tunnel_${lp}.log" 2>&1 < /dev/null &
  sleep 2
  code=$(curl -s -m 8 -o /dev/null -w '%{http_code}' "http://127.0.0.1:${lp}/" 2>/dev/null)
  echo "$(date +%H:%M:%S) node1 tunnel ${lp}->${rp} rebuilt health=${code}" >> "$LOG/tunnel_sup_n1_5.log"
}
run_pass(){ local s; for s in "${MAPS[@]}"; do ensure_one "$s"; done; }
if [ "${1:-}" = "--watch" ]; then while true; do run_pass; sleep 20; done
else run_pass; for s in "${MAPS[@]}"; do lp=${s%%:*}; printf '%s->%s %s\n' "$lp" "${s##*:}" "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$lp/)"; done; fi
