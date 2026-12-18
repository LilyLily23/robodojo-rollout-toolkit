#!/bin/bash
# tunnels_local.sh -- dedicated SSH tunnel per local worker (2026-10-28 rewrite).
#
# Why: all five -L forwards used to live inside ONE ssh process, i.e. one TCP
# connection. The home upload link is ~2.2 MB/s total, and one ssh TCP stream
# multiplexes badly: every worker got ~0.55 MB/s and head-of-line blocking made
# cells take 20-40 min. One ssh process per forwarded port removes the
# multiplexing interference (aggregate stays WAN-bound, but scheduling is fair
# and a wedged stream cannot stall the other workers).
#
# Idempotent: creates whichever forward is missing; checks health with
# curl 426 and rebuilds the dead ones. Run it in a loop (--watch) or once.
#
# Usage: tunnels_local.sh [--watch]
set -uo pipefail

HOST=113.56.214.18
SSH_PORT=41275
VALUE=(
  "7101:6021"   # VPP2 stack_blocks  #1  (local sb worker)
  "7102:6022"   # VPP2 insert_tubes  #1  (local it worker)
  "7103:6023"   # VPP2 stack_blocks  #2  (spare / 2nd sb worker)
  "7104:6024"   # VPP2 insert_tubes  #2  (spare / 2nd it worker)
  "7105:6011"   # Pi_05  (farm worker)
)
LOG=/media/star/Work/Sim/timing_value_rd/logs
mkdir -p "$LOG"

# NOTE (2026-10-28 root-cause): the health probe MUST NOT rebuild a forward
# just because an HTTP GET fails. While a policy server executes a multi-second
# inference the asyncio event loop is busy, so a timing-out curl says nothing
# about the tunnel -- and rebuilding the ssh process kills the worker's live
# WebSocket session, causing reconnect storms ("隧道假死" mystery).
# Data-driven rule: rebuild only if (a) the forward listener vanished (ssh
# dead), or (b) curl failed FAIL_LIMIT consecutive probes AND there is no
# established client session on that port.
FAIL_LIMIT=4
declare -A FAILS=()
STATE=/tmp/rd_tunnel_fails

ensure_one() {
  local spec=$1 lp rp has_listener est code
  lp=${spec%%:*}; rp=${spec##*:}
  has_listener=$(ss -tln 2>/dev/null | grep -c "127.0.0.1:${lp} ")
  est=$(ss -tn 2>/dev/null | grep -c "127.0.0.1:${lp} ")
  code=$(curl -s -m 8 -o /dev/null -w '%{http_code}' "http://127.0.0.1:${lp}/" 2>/dev/null)
  if [ "$has_listener" -ge 1 ] && [ "$code" = "426" ]; then
    FAILS[$lp]=0; return 0
  fi
  if [ "$has_listener" -ge 1 ] && [ "$est" -ge 1 ]; then
    # listener exists and a client session is established -> leave it alone
    FAILS[$lp]=0; return 0
  fi
  FAILS[$lp]=$(( ${FAILS[$lp]:-0} + 1 ))
  if [ "$has_listener" -ge 1 ] && [ "${FAILS[$lp]}" -lt "$FAIL_LIMIT" ]; then
    return 0
  fi
  FAILS[$lp]=0
  # kill only OUR ssh processes for this exact forward (pattern lives in this file)
  pkill -9 -f "ssh -N -p ${SSH_PORT} .*-L ${lp}:localhost:${rp} " 2>/dev/null
  sleep 1
  setsid nohup ssh -N -p "$SSH_PORT" \
    -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
    -o ExitOnForwardFailure=yes -o StrictHostKeyChecking=no \
    -L "${lp}:localhost:${rp}" root@"$HOST" \
    >> "$LOG/tunnel_${lp}.log" 2>&1 < /dev/null &
  sleep 2
  code=$(curl -s -m 8 -o /dev/null -w '%{http_code}' "http://127.0.0.1:${lp}/" 2>/dev/null)
  echo "$(date +%H:%M:%S) tunnel ${lp}->${rp} rebuilt listener=$has_listener health=${code}" >> "$LOG/tunnel_sup.log"
}

run_pass() {
  local spec
  for spec in "${VALUE[@]}"; do ensure_one "$spec"; done
}

if [ "${1:-}" = "--watch" ]; then
  while true; do run_pass; sleep 20; done
else
  run_pass
  for spec in "${VALUE[@]}"; do
    lp=${spec%%:*}
    printf '%-5s %s\n' "$lp" "$(curl -s -m 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:${lp}/")"
  done
fi
