#!/usr/bin/env bash
set -euo pipefail
umask 077
project=${SIM_PROJECT_ROOT:-$HOME/Projects/Sim}
data=${SIM_DATA_ROOT:-/shared/public/hehexie/Sim}
runtime=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
run=$(realpath -- "${1:?Supply the run directory}")
plan=$(realpath -- "${2:?Supply the shard index}")
index=${SLURM_ARRAY_TASK_ID:?Run with a Slurm job array}
[[ $run == "$data/runs/"* && $plan == "$run/"* ]]
[[ -n ${CUDA_VISIBLE_DEVICES:-} && $CUDA_VISIBLE_DEVICES != *,* ]]
row=$(awk -F '\t' -v id="$index" '$1 == id { print; found++ } END { exit(found != 1) }' "$plan")
IFS=$'\t' read -r shard task budget cells <<<"$row"
[[ $cells == "$run/"* && -s $cells ]]
log="$run/logs/${SLURM_ARRAY_JOB_ID}_$index"
mkdir -p -- "$log"
exec 9>"$cells.lock"
flock -n 9
export RD_ROOT="$project/projects/RoboDojo"
export SIM_PYTHONPATH="$RD_ROOT:$RD_ROOT/XPolicyLab:$data/v2/takeover_wallx/scripts:$data/v2/takeover_restore/bin:$data/v2/farm_r1124/ops/tko"
export RD_OBS_SHRINK=1 RD_TKO_CAPTURE=1 RD_TKO_GARMENT_MATCH=order RD_POLICY=WallX
export RD_TKO_RESTORE_ONLY=0 RD_TKO_DRIFT_ONLY=0 RD_TKO_REPLAY_NEXT=0
export ROBODOJO_EVAL_ROOT="$log/eval" ROBODOJO_RUN_ID="wallx_b3_${SLURM_ARRAY_JOB_ID}_$index"
export OMP_NUM_THREADS=4
port=$(python3 - <<'PY'
import socket
with socket.socket() as listener:
    listener.bind(('127.0.0.1', 0))
    print(listener.getsockname()[1])
PY
)
server_pid=
cleanup() {
    if [[ -n $server_pid ]] && kill -0 "$server_pid" 2>/dev/null; then
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
printf 'START %s host=%s array=%s task=%s n=%s cuda=%s port=%s\n' "$(date -Is)" "$(hostname -s)" "$SLURM_ARRAY_JOB_ID/$index" "$task" "$(wc -l < "$cells")" "$CUDA_VISIBLE_DEVICES" "$port"
env POLICY_DATA_ROOT="$data" "$project/runtime/policy/policy.sh" wallx serve "$task" "$port" >"$log/server.log" 2>&1 &
server_pid=$!
ready=0
for ((poll=0; poll<210; poll++)); do
    if ! kill -0 "$server_pid" 2>/dev/null; then
        printf 'WallX exited during startup. See %s/server.log\n' "$log" >&2
        exit 3
    fi
    if ss -H -ltnp "sport = :$port" | awk -v pid="pid=$server_pid," 'index($0,pid) { ready=1 } END { exit(!ready) }'; then
        ready=1
        break
    fi
    sleep 2
done
[[ $ready -eq 1 ]] || { printf 'WallX service timed out. See %s/server.log\n' "$log" >&2; exit 3; }
printf 'WallX ready %s pid=%s\n' "$(date -Is)" "$server_pid"
read -r first_selector _ < "$cells"
"$project/runtime/sim/run.sh" "$runtime/takeover_wallx_b3.py" \
    --headless --enable_cameras --mode restore --task "$task" --L "$budget" \
    --cells-file "$cells" --selector "$first_selector" --out "$run/results" \
    --restore-max-lookback 16 --server "$port"
printf 'END %s %s/%s\n' "$(date -Is)" "$SLURM_ARRAY_JOB_ID" "$index"
