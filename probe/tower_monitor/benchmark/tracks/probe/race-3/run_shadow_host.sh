#!/usr/bin/env bash
set -euo pipefail
[[ $# -ge 3 && ${1:-} =~ ^(cpu|cuda)$ ]]
platform=$1
port=$2
run_dir=$3
shift 3
[[ $# -ge 1 && -d $run_dir && ! -e $run_dir/policy.log ]]
entry=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
project=/media/star/Work/Sim
export SIM_PROJECT_ROOT=$project SIM_DATA_ROOT=$project PI05_PYTHON=$project/pi05_env/bin/python
export JAX_PLATFORMS=$platform
if [[ $platform == cpu ]]; then
    export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
else
    [[ ${RACE3_GPU0_RELEASED:-} == 1 && ${CUDA_VISIBLE_DEVICES:-} == 0 ]]
    now=$(TZ=Asia/Shanghai date +%s)
    first=$(TZ=Asia/Shanghai date -d '2026-11-26 18:00:00' +%s)
    last=$(TZ=Asia/Shanghai date -d '2026-11-26 18:43:00' +%s)
    [[ $now -ge $first && $now -lt $last ]]
    wall_limit=$((last - now))
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=1
fi
policy_dir="$project/projects/RoboDojo/XPolicyLab/policy/Pi_05"
export PYTHONPATH="$project/projects/RoboDojo:$project/projects/RoboDojo/XPolicyLab:$policy_dir/openpi/src:$policy_dir/openpi/packages/openpi-client/src"
export RACE3_POLICY_CACHE="$PWD/$run_dir/.policy-cache"
if [[ $platform == cuda ]]; then
    timeout --signal=TERM --kill-after=12 "$wall_limit" bash "$entry/start_policy.sh" "$port" >"$run_dir/policy.log" 2>&1 &
else
    bash "$entry/start_policy.sh" "$port" >"$run_dir/policy.log" 2>&1 &
fi
local_policy_pid=$!
trap 'kill "$local_policy_pid" 2>/dev/null || true; wait "$local_policy_pid" 2>/dev/null || true' EXIT
ready=0
for _ in $(seq 1 85); do
 if bash "$entry/start_policy.sh" ready "$port" >"$run_dir/ready.last" 2>&1; then ready=1; break; fi
 kill -0 "$local_policy_pid" 2>/dev/null || break
 sleep 3
done
[[ $ready == 1 ]]
status=0
for packed in "$@"; do
    runner=shadow_batch.py
    args=(--root "$packed")
    if [[ -f $packed/diagnostic-prepared.json ]]; then
        [[ ${RACE3_DIAGNOSTIC_POLICY:-0} == 1 ]]
        runner=run_diagnostics.py
    elif [[ -f $packed/prepared.json ]]; then
        runner=offline_shadow.py
        args=(--prepared "$packed/prepared.json")
        if [[ -f $packed/stock-noise.flag ]]; then
            args+=(--stock-noise)
        fi
    fi
    printf '%s start %s\n' "$(TZ=Asia/Shanghai date -Iseconds)" "$packed"
    if "$PI05_PYTHON" -B "$entry/$runner" infer "${args[@]}" --port "$port"; then
        printf '%s completed %s\n' "$(TZ=Asia/Shanghai date -Iseconds)" "$packed"
    else
        code=$?
        printf '%s failed %s exit=%d\n' "$(TZ=Asia/Shanghai date -Iseconds)" "$packed" "$code" >&2
        status=$code
        kill -0 "$local_policy_pid" 2>/dev/null || break
    fi
done
exit "$status"
