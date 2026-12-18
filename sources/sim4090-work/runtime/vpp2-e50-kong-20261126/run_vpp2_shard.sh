#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
project=${SIM_PROJECT_ROOT:-$HOME/Projects/Sim}
data=${SIM_DATA_ROOT:-/shared/public/hehexie/Sim}
previous="$project/runtime/wallx-b3-20261125"
run=$(realpath -- "${1:?Supply the VPP2 run directory}")
plan=$(realpath -- "${2:?Supply a shard index}")
port=${3:?Supply the worker loopback VPP2 port}
index=${SLURM_ARRAY_TASK_ID:?Start with a Slurm array}
[[ "$run" == "$data/runs/vpp2-e50-kong-20261126" && "$plan" == "$run/plan/"* ]]
[[ -n ${CUDA_VISIBLE_DEVICES:-} && $CUDA_VISIBLE_DEVICES != *,* ]]
[[ "$port" =~ ^[0-9]+$ ]] && ((port >= 20750 && port <= 20799))
row=$(awk -F '\t' -v id="$index" '$1 == id { print; found++ } END { exit(found != 1) }' "$plan")
IFS=$'\t' read -r shard task budget cells <<<"$row"
[[ $task == make_kong && $budget == 600 && $cells == "$run/plan/"* && -s $cells ]]
log="$run/logs/${SLURM_ARRAY_JOB_ID}_$index"
lock_dir="$run/production/locks"
mkdir -p -- "$log" "$lock_dir"
lock_id=$(printf '%s' "$plan/$index" | sha256sum)
exec 9>"$lock_dir/${lock_id%% *}.lock"
flock -n 9

export RD_ROOT="$project/projects/RoboDojo"
export SIM_PYTHONPATH="$RD_ROOT:$RD_ROOT/XPolicyLab:$data/v2/takeover_wallx/scripts:$data/v2/takeover_restore/bin:$data/v2/farm_r1124/ops/tko"
export RD_OBS_SHRINK=1 RD_TKO_CAPTURE=1 RD_POLICY=VPP2
export RD_TKO_RESTORE_ONLY=0 RD_TKO_DRIFT_ONLY=0 RD_TKO_REPLAY_NEXT=0
export SIM_STATE_ROOT="$run/production/sim-state" OMP_NUM_THREADS=4
material_host=omniverse-content-production.s3.us-west-2.amazonaws.com

printf 'RESERVED %s numeric_job=%s host=%s array=%s port=%s cells=%s\n' "$(date -Is)" "$SLURM_JOB_ID" "$(hostname -s)" "$SLURM_ARRAY_JOB_ID/$index" "$port" "$(wc -l < "$cells")"
if ! python3 -B - "$port" <<'PY'
import socket
import sys
import time

port = int(sys.argv[1])
deadline = time.monotonic() + 600
while time.monotonic() < deadline:
    try:
        with socket.create_connection(('127.0.0.1', port), timeout=2):
            raise SystemExit(0)
    except OSError:
        time.sleep(5)
raise SystemExit('Timed out waiting for the VPP2 loopback relay')
PY
then
    exit 3
fi
printf 'RELAY AVAILABLE %s host=%s port=%s\n' "$(date -Is)" "$(hostname -s)" "$port"

result=0
cell_count=0
while IFS=$'\t' read -r selector layout t traj objstate step tag; do
    cell_count=$((cell_count + 1))
    cell_file="$log/$cell_count.cells"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$selector" "$layout" "$t" "$traj" "$objstate" "$step" "$tag" >"$cell_file"
    start=$SECONDS
    rc=124
    for launch in 1 2 3; do
        remaining=$((4200 - (SECONDS - start)))
        if ((remaining <= 0)); then
            rc=124
            break
        fi
        ROBODOJO_EVAL_ROOT=$(mktemp -d -- "$log/eval-$cell_count-$launch.XXXXXX")
        export ROBODOJO_EVAL_ROOT
        export RD_TKO_RESET_MARKER="$ROBODOJO_EVAL_ROOT/scene-reset"
        export ROBODOJO_RUN_ID="vpp2_e50_kong_${SLURM_ARRAY_JOB_ID}_${index}_${cell_count}_${launch}"
        if env NO_PROXY="${NO_PROXY:+$NO_PROXY,}$material_host" no_proxy="${no_proxy:+$no_proxy,}$material_host" \
            timeout --kill-after=30s "${remaining}s" "$project/runtime/sim/run.sh" "$previous/takeover_wallx_b3_prod.py" \
            --expert VPP2 --headless --enable_cameras --mode restore --task "$task" --L "$budget" \
            --cells-file "$cell_file" --selector "$selector" --out "$run/production/results" \
            --restore-max-lookback 16 --restore-pre 16 --server "$port"; then
            rc=0
        else
            rc=$?
        fi
        if [[ -s $RD_TKO_RESET_MARKER ]] && ((rc == 0 || rc == 4)); then
            rc=75
        fi
        if ((launch == 3 || (rc != 75 && rc != 139))); then
            break
        fi
        printf 'CELL RESTART %s %s %s %s rc=%s launch=%s\n' "$tag" "$selector" "$layout" "$t" "$rc" "$((launch + 1))" >&2
    done
    if ((rc == 0)); then
        if python3 -B - "$run/production/results/$tag/$task/selector$selector/layout$layout" "$t" "$step" "$budget" <<'PY'
from pathlib import Path
import json
import sys

folder, time, step, budget = sys.argv[1:]
path = Path(folder) / f't{float(time):g}' / 'best_of_3.json'
try:
    doc = json.loads(path.read_bytes())
    assert doc['complete'] is True and doc['switch_step'] == int(step) and doc['L'] == int(budget)
except (AssertionError, KeyError, OSError, ValueError) as exc:
    raise SystemExit(f'Missing or incomplete VPP2 ledger {path}: {exc}')
PY
        then
            printf 'CELL COMPLETE %s %s %s %s\n' "$tag" "$selector" "$layout" "$t"
        else
            result=4
        fi
    else
        printf 'CELL EXIT %s %s %s %s rc=%s\n' "$tag" "$selector" "$layout" "$t" "$rc" >&2
        result=4
    fi
done <"$cells"
exit "$result"
