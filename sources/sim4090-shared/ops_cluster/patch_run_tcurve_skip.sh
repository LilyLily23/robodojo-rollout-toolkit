#!/bin/bash
# Tighten run_tcurve strike logic: also treat server/network error passes as SKIP (no strike).
set -uo pipefail
F=/mnt/public/hhx/Sim/run_tcurve.sh
B=$F.bak_skip_$(date +%H%M%S)
cp -p "$F" "$B"
python3 - "$F" <<'PY'
import sys
p=sys.argv[1]
s=open(p).read()
old="""      ATT=$(printf '%s\\n' "${SEG:-}" | grep -ac 'CELLSTART' || true)
      SKP=$(printf '%s\\n' "${SEG:-}" | grep -ac 'CELLSKIP' || true)
      # A pass that skipped every cell (live claim held by another worker) or never
      # started a cell (server not ready / startup failure) is NOT a crash: no strike.
      if [ "${ATT:-0}" -eq 0 ] || { [ "${ATT:-0}" -gt 0 ] && [ "${SKP:-0}" -ge "${ATT:-0}" ]; }; then"""
new="""      ATT=$(printf '%s\\n' "${SEG:-}" | grep -ac 'CELLSTART' || true)
      SKP=$(printf '%s\\n' "${SEG:-}" | grep -ac 'CELLSKIP' || true)
      # Server/network failure (policy server hiccup, WS drop, connect failure) is NOT
      # this client's crash: no strike (cell will be retried by a later pass).
      ERRS=$(printf '%s\\n' "${SEG:-}" | grep -acE 'WsError|ConnectionError|failed to connect|did not receive a valid HTTP response|SESSION_ENDED|Session capacity exhausted' || true)
      # A pass that skipped every cell (live claim held by another worker), never
      # started a cell (server not ready / startup failure), or died on a server/network
      # error is NOT a crash: no strike.
      if [ "${ATT:-0}" -eq 0 ] || { [ "${ATT:-0}" -gt 0 ] && [ "${SKP:-0}" -ge "${ATT:-0}" ]; } || [ "${ERRS:-0}" -gt 0 ]; then"""
assert old in s, "pattern not found"
s=s.replace(old,new)
open(p,'w').write(s)
print("patched")
PY
bash -n "$F" && echo "syntax OK" || { echo "SYNTAX FAIL - restoring"; cp -p "$B" "$F"; exit 1; }
echo "backup=$B"
