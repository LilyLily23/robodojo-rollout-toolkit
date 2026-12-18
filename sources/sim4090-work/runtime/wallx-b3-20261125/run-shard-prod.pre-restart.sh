#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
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
lock_dir="$run/production/locks"
mkdir -p -- "$log" "$lock_dir"
lock_id=$(printf '%s' "$plan/$index" | sha256sum)
exec 9>"$lock_dir/${lock_id%% *}.lock"
flock -n 9 || { printf 'Shard already running: %s row %s\n' "$plan" "$index" >&2; exit 4; }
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
for ((poll=0; poll<360; poll++)); do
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
result=0
cell_count=0
while IFS=$'\t' read -r selector layout t traj objstate step tag; do
    cell_count=$((cell_count + 1))
    cell_file="$log/$cell_count.cells"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$selector" "$layout" "$t" "$traj" "$objstate" "$step" "$tag" >"$cell_file"
    export ROBODOJO_EVAL_ROOT="$log/eval-$cell_count"
    export ROBODOJO_RUN_ID="wallx_b3_${SLURM_ARRAY_JOB_ID}_${index}_${cell_count}"
    material_host=omniverse-content-production.s3.us-west-2.amazonaws.com
    if env NO_PROXY="${NO_PROXY:+$NO_PROXY,}$material_host" no_proxy="${no_proxy:+$no_proxy,}$material_host" \
        timeout --kill-after=30s 36m "$project/runtime/sim/run.sh" "$runtime/takeover_wallx_b3_prod.py" \
        --headless --enable_cameras --mode restore --task "$task" --L "$budget" \
        --cells-file "$cell_file" --selector "$selector" --out "$run/production/results" \
        --restore-max-lookback 16 --restore-pre "${RD_PRODUCTION_RESTORE_PRE:-16}" --server "$port"; then
        if python3 -B - "$run/production/results/$tag/$task/selector$selector/layout$layout" "$t" "$step" "$budget" <<'PY'
import json
from pathlib import Path
import sys
base, time, step, budget = sys.argv[1:]
path = Path(base) / f't{float(time):g}' / 'best_of_3.json'
try:
    doc = json.loads(path.read_text())
    assert doc.get('complete') is True
    assert doc['switch_step'] == int(step) and doc['L'] == int(budget)
except (AssertionError, KeyError, OSError, ValueError) as exc:
    raise SystemExit(f'Missing or incomplete result ledger {path}: {exc}')
PY
        then
            printf 'CELL COMPLETE %s %s %s %s\n' "$tag" "$selector" "$layout" "$t"
        else
            result=4
        fi
    else
        rc=$?
        printf 'CELL EXIT %s %s %s %s rc=%s\n' "$tag" "$selector" "$layout" "$t" "$rc" >&2
        result=4
    fi
done <"$cells"
exit "$result"
