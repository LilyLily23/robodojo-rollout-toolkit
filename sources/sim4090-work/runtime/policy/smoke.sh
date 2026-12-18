#!/usr/bin/env bash
set -euo pipefail

policy=${1:?Usage: smoke.sh POLICY TASK PORT}
task=${2:?Usage: smoke.sh POLICY TASK PORT}
port=${3:?Usage: smoke.sh POLICY TASK PORT}
[[ "$port" =~ ^[0-9]{1,5}$ ]] && (( 10#$port >= 1 && 10#$port <= 65535 )) || exit 2
port=$((10#$port))
case "$policy" in
  pi05) startup_timeout=${POLICY_SMOKE_STARTUP_TIMEOUT:-180} ;;
  wallx) startup_timeout=${POLICY_SMOKE_STARTUP_TIMEOUT:-300} ;;
  *) printf 'Unknown policy: %s\n' "$policy" >&2; exit 2 ;;
esac
[[ "$startup_timeout" =~ ^[1-9][0-9]*$ ]] || exit 2

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export POLICY_HOST=127.0.0.1
if [[ -n "$(ss -H -ltn "sport = :$port")" ]]; then
  printf 'Port %s is already listening.\n' "$port" >&2
  exit 1
fi

"$here/policy.sh" "$policy" assets
log=$(mktemp -d -- "$here/logs/model-$policy.XXXXXX")
printf 'Evidence directory: %s\n' "$log"
"$here/policy.sh" "$policy" serve "$task" "$port" >"$log/server.log" 2>&1 &
server_pid=$!
cleanup() {
  kill -TERM "$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

record_gpu() {
  {
    printf '%s\n' "$1"
    nvidia-smi --query-compute-apps=pid,gpu_uuid,used_gpu_memory --format=csv,noheader \
      | awk -F, -v pid="$server_pid" '$1 == pid {print}'
  } >>"$log/gpu.log" || true
}

started=$SECONDS
while kill -0 "$server_pid" 2>/dev/null; do
  listener=$(ss -H -ltnp "sport = :$port")
  if [[ "$listener" == *"127.0.0.1:$port"* && "$listener" == *"pid=$server_pid,"* ]]; then
    {
      printf 'Listening after %ss on port %s\n' "$((SECONDS - started))" "$port"
      printf '%s\n' "$listener"
    } | tee "$log/health.log"
    record_gpu "Model ready"
    timeout 180s "$here/policy.sh" "$policy" probe "$task" "$port" 2>&1 | tee "$log/probe.log"
    record_gpu "After inference"
    exit 0
  fi
  (( SECONDS - started < startup_timeout )) || break
  sleep 2
done
printf 'Websocket server unavailable after %ss. Inspect %s/server.log\n' "$((SECONDS - started))" "$log" >&2
exit 1
