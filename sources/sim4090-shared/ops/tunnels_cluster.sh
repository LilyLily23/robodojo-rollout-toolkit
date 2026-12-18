#!/bin/bash
# tunnels_cluster.sh -- per-worker dedicated SSH tunnels from a 4090 cluster node
# to the A100 policy servers (2026-10-28 rewrite).
#
# One ssh process per forwarded port (the old single 5x-L ssh was a shared TCP
# stream = head-of-line blocking). Idempotent + health-checked with curl 426.
# Detects the node by hostname; node1 and node2 use DISJOINT A100 ports so that
# one VPP2 instance never serves two clients (history mixing).
#
#   local  : 7101->6021 sb, 7102->6022 it, 7105->6011 pi05
#   node1  : 7201->6023 sb, 7202->6024 it          (SLOT_LIST 1,2,3)
#   node2  : 7211->6025 sb, 7212->6026 it          (SLOT_LIST 4,5,6,7)
#
# Usage: tunnels_cluster.sh [--watch]
set -uo pipefail
HOST=113.56.214.18
SSH_PORT=41275

case "$(hostname)" in
  *ddrgpukwf*|*devmachine-0*) : ;;  # placeholder, resolved below
esac
if hostname | grep -q "ddrgpukwfkezrg6e"; then
  NODE=1; MAPS=("7201:6023" "7202:6024")
elif hostname | grep -q "ddrjxz6yfwo4ariy"; then
  NODE=2; MAPS=("7211:6025" "7212:6026")
else
  echo "unknown node hostname=$(hostname)" >&2
  # allow override for testing: CLUSTER_NODE=1|2
  case "${CLUSTER_NODE:-1}" in
    1) NODE=1; MAPS=("7201:6023" "7202:6024") ;;
    *) NODE=2; MAPS=("7211:6025" "7212:6026") ;;
  esac
fi
LOG=/mnt/public/hhx/Sim/logs
mkdir -p "$LOG"

# Same data-driven rule as tunnels_local.sh: a slow/busy server event loop must
# NOT be mistaken for a dead tunnel (rebuilding kills live WS sessions).
FAIL_LIMIT=4
declare -A FAILS=()
ensure_one() {
  local spec=$1 lp rp has_listener est code
  lp=${spec%%:*}; rp=${spec##*:}
  has_listener=$(ss -tln 2>/dev/null | grep -c "127.0.0.1:${lp} ")
  est=$(ss -tn 2>/dev/null | grep -c "127.0.0.1:${lp} ")
  code=$(curl -s -m 8 -o /dev/null -w '%{http_code}' "http://127.0.0.1:${lp}/" 2>/dev/null)
  if [ "$has_listener" -ge 1 ] && [ "$code" = "426" ]; then FAILS[$lp]=0; return 0; fi
  if [ "$has_listener" -ge 1 ] && [ "$est" -ge 1 ]; then FAILS[$lp]=0; return 0; fi
  FAILS[$lp]=$(( ${FAILS[$lp]:-0} + 1 ))
  if [ "$has_listener" -ge 1 ] && [ "${FAILS[$lp]}" -lt "$FAIL_LIMIT" ]; then return 0; fi
  FAILS[$lp]=0
  pkill -9 -f "ssh -N -p ${SSH_PORT} .*-L ${lp}:localhost:${rp} " 2>/dev/null
  sleep 1
  setsid nohup ssh -N -p "$SSH_PORT" \
    -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
    -o ExitOnForwardFailure=yes -o StrictHostKeyChecking=no \
    -L "${lp}:localhost:${rp}" root@"$HOST" \
    >> "$LOG/tunnel_${lp}.log" 2>&1 < /dev/null &
  sleep 2
  code=$(curl -s -m 8 -o /dev/null -w '%{http_code}' "http://127.0.0.1:${lp}/" 2>/dev/null)
  echo "$(date +%H:%M:%S) node${NODE} tunnel ${lp}->${rp} rebuilt listener=$has_listener health=${code}" >> "$LOG/tunnel_sup_n${NODE}.log"
}

run_pass() {
  local spec
  for spec in "${MAPS[@]}"; do ensure_one "$spec"; done
}

if [ "${1:-}" = "--watch" ]; then
  while true; do run_pass; sleep 20; done
else
  run_pass
  for spec in "${MAPS[@]}"; do
    lp=${spec%%:*}
    printf 'node%s %-5s %s\n' "$NODE" "$lp" "$(curl -s -m 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:${lp}/")"
  done
fi
