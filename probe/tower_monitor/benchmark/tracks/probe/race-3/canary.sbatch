#!/usr/bin/env bash
#SBATCH --job-name=tower-probe3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=42G
#SBATCH --time=00:55:00
set -euo pipefail
umask 077
stage=${1:?Provide staged source root}
plan=${2:?Provide canary plan}
cell=${3:?Provide plan cell index}
shift 3
[[ $# -gt 0 ]]
entry=$stage/benchmark/tracks/probe/race-3
layout_splits=$stage/benchmark/development/race-2/layout_splits.json
project=${SIM_PROJECT_ROOT:-/shared/home/hehexie/Projects/Sim}
data=${SIM_DATA_ROOT:-/shared/public/hehexie/Sim}
rd=${RD_ROOT:-$project/projects/RoboDojo}
driver=$data/v2/farm_r1124/ops/farm_rollout_r1124.py
output=$stage/job-${SLURM_JOB_ID:?}
port=$((25000 + (SLURM_JOB_ID % 20000)))
mkdir -- "$output"
export RACE3_POLICY_CACHE="$output/.policy-cache" RD_ROOT="$rd" RD_OBS_SHRINK=1
export SIM_PYTHONPATH="$rd:$rd/XPolicyLab:$(dirname -- "$driver")" RD_SCOPE_TRANSIENT=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6
export PATH="$project/.venv-sim/bin:$PATH"
printf 'Started %s; CUDA %s; host %s; root %s\n' "$(date -Iseconds)" "${CUDA_VISIBLE_DEVICES:?}" "$(hostname)" "$output"
"$project/.venv-sim/bin/python" -B "$entry/live_driver.py" --driver "$driver" --preflight
bash "$entry/start_policy.sh" "$port" >"$output/policy.log" 2>&1 &
policy_pid=$!
trap 'kill "$policy_pid" 2>/dev/null || true; wait "$policy_pid" 2>/dev/null || true' EXIT
ready=0
for _ in $(seq 1 65); do
    if bash "$entry/start_policy.sh" ready "$port" >"$output/ready.last" 2>&1; then
        ready=1
        break
    fi
    kill -0 "$policy_pid" 2>/dev/null || break
    sleep 3
done
[[ $ready == 1 ]]
sha256sum "$plan" "$layout_splits" "$entry/live_driver.py" "$entry/race3_rpc.py" >"$output/fingerprints.txt"
status=0
gate_args=()
if [[ -f $entry/code-gate-v1.json ]]; then
    gate_args=(--code-gate "$entry/code-gate-v1.json")
fi
archive_args=()
if [[ -n ${RACE3_ARCHIVE:-} ]]; then
    archive_args=(--archive "$RACE3_ARCHIVE")
fi
if [[ -n ${RACE3_CHUNK_START:-} ]]; then
    archive_args+=(--anchor-chunk-start "$RACE3_CHUNK_START")
fi
if [[ -n ${RACE3_REPLAN_AFTER:-} ]]; then
    archive_args+=(--replan-after "$RACE3_REPLAN_AFTER")
fi
if [[ -n ${RACE3_SHADOW_STEPS:-} ]]; then
    read -r -a ticks <<<"$RACE3_SHADOW_STEPS"
    archive_args+=(--shadow-steps "${ticks[@]}")
fi
for mode in "$@"; do
    if bash "$entry/run_sim.sh" "$project/runtime/sim/run.sh" "$output/.sim-state" \
        "$entry/live_driver.py" --driver "$driver" --layout-splits "$layout_splits" --plan "$plan" \
        --cell "$cell" --mode "$mode" --port "$port" --out "$output/$mode" "${gate_args[@]}" "${archive_args[@]}" >"$output/$mode.log" 2>&1; then
        printf '%s launcher_status=0 %s\n' "$mode" "$(date -Iseconds)"
    else
        code=$?
        printf '%s launcher_status=%s %s\n' "$mode" "$code" "$(date -Iseconds)"
        status=1
    fi
    if [[ $(printf '%s\n' "$output/$mode"/build_tower/selector*/layout*/live-audit.json | wc -l) != 1 ]] || \
        ! compgen -G "$output/$mode/build_tower/selector*/layout*/live-audit.json" >/dev/null; then
        printf '%s failed publication check\n' "$mode"
        status=1
    fi
done
exit "$status"
