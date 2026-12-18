#!/usr/bin/env bash
#SBATCH --job-name=cap-1126-replay
#SBATCH --gres=shard:3
#SBATCH --cpus-per-task=6
#SBATCH --mem=17G
#SBATCH --time=04:00:00
set -euo pipefail
umask 077
ulimit -c 0

project=$HOME/Projects/Sim
data=/shared/public/hehexie/Sim
run="$data/runs/cap-replay-1126"
runtime=${1:?Supply the immutable CAP runtime}
queue=${2:?Supply the CAP queue}
[[ $runtime == "$project/runtime/cap-replay-1126-v"[0-9]* && $(realpath -e -- "$runtime") == "$runtime" ]]
[[ $queue == "$run/"* && $(realpath -e -- "$queue") == "$queue" ]]
launcher=()
dev_gpu=${CAP_REPLAY_DEV_GPU:-}
if [[ -n $dev_gpu ]]; then
    [[ $(hostname -s) == dev && $dev_gpu =~ ^[0-7]$ && -z ${SLURM_JOB_ID:-} ]]
    shard=${3:?Supply the CAP queue shard}
    label="dev-$dev_gpu-$shard"
    launcher=(--dev-gpu "$dev_gpu")
else
    shard=${SLURM_ARRAY_TASK_ID:?Submit this script as a Slurm array}
    [[ -n ${CUDA_VISIBLE_DEVICES:-} && $CUDA_VISIBLE_DEVICES != *,* ]]
    label="${SLURM_ARRAY_JOB_ID}_$shard"
fi
[[ $shard =~ ^[0-9]+$ ]]
export RD_ROOT="$project/projects/RoboDojo"
export SIM_PYTHONPATH="$runtime:$RD_ROOT:$RD_ROOT/XPolicyLab:$data/v2/takeover_wallx/scripts:$data/v2/takeover_restore/bin"
export RD_TKO_GARMENT_MATCH=strip RD_TKO_WARM_HIDE=0 RD_TKO_CAPTURE=1
export RD_TKO_DRIFT_ONLY=0 RD_TKO_RESTORE_ONLY=0 RD_TKO_SKIP_DONE=0 RD_OBS_SHRINK=1
export RD_REPAIR_RENDER=dlaa_after_restore RD_REPAIR_PROBE=0 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}omniverse-content-production.s3.us-west-2.amazonaws.com"
export no_proxy="${no_proxy:+$no_proxy,}omniverse-content-production.s3.us-west-2.amazonaws.com"
scratch="/tmp/rd-repair-1126-$UID"
mkdir -p -- "$scratch"
[[ -O $scratch && $(realpath -- "$scratch") == "$scratch" && ! -L $scratch ]]
export SIM_STATE_ROOT="$scratch/kit-state"
export RD_REPAIR_MATERIAL_ROOT="$data/runs/repair-1126/production/results"
if [[ -n $dev_gpu ]]; then
    exec 9>"$scratch/dev-gpu-$dev_gpu.lock"
    flock -n 9
fi
result_set=${CAP_RESULT_SET:-results}
[[ $result_set == results || $result_set == production-results ]]
logs="$run/logs/$label"
mkdir -p -- "$logs" "$run/$result_set" "$run/locks"
mapfile -t cases <"$queue/$shard.list"
(( ${#cases[@]} > 0 ))
failures=0
for case in "${cases[@]}"; do
    [[ $case =~ ^clean[12]_(build_tower|fold_clothes|make_kong|pour_liquid_into_cup|put_bottles_into_dustbin|stack_bowls)_s[0-9]+_l[0-9]+$ ]]
    entry="$queue/$case.json"
    target="$run/$result_set/$case"
    exec {case_lock}>"$run/locks/$case.lock"
    if ! flock -n "$case_lock"; then
        printf 'In progress on another worker %s\n' "$case"
        exec {case_lock}>&-
        continue
    fi
    if [[ -s $target/receipt.json ]]; then
        printf 'Already completed %s\n' "$case"
        exec {case_lock}>&-
        continue
    fi
    [[ -s $entry && ! -e $target && $(realpath -m -- "$target") == "$target" ]]
    if [[ -n $dev_gpu ]]; then
        for probe in 1 2 3 4; do
            used=$(nvidia-smi -i "$dev_gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
            if [[ $used =~ ^[0-9]+$ ]] && ((used < 200)); then break; fi
            if ((probe == 4)); then
                printf 'GPU %s in use (%s MiB). Keeping the remaining cases in Slurm.\n' "$dev_gpu" "$used"
                exit 0
            fi
            sleep 10
        done
    fi
    attempt=$(mktemp -d -- "$logs/$case.XXXXXXXX")
    [[ $(realpath -e -- "$attempt") == "$attempt" && $attempt == "$logs/$case."* ]]
    export ROBODOJO_EVAL_ROOT="$attempt/eval" ROBODOJO_RUN_ID="cap1126_${label}_${case}"
    export RD_TKO_RESET_MARKER="$attempt/reset"
    printf 'Starting CAP replay %s %s\n' "$case" "$(date -Is)"
    timeout --kill-after=30s 3600s "$project/runtime/sim/run.sh" "${launcher[@]}" "$runtime/cap_replay.py" \
      --entry "$entry" --out "$attempt/output" --rd-root "$RD_ROOT" --runtime "$runtime" \
      --headless --enable_cameras >"$attempt/replay.log" 2>&1 || true
    if python3 -B "$runtime/cap_verify_receipt.py" "$entry" "$attempt/output" --driver-version 2 &&
       "$project/.venv-sim/bin/python" -Bu "$runtime/verify_restore_readback.py" \
         --entry "$entry" --result "$attempt/output" --runtime "$runtime" >"$attempt/source-readback.json"; then
        [[ $(realpath -e -- "$attempt/output") == "$attempt/output" && $(realpath -m -- "$target") == "$target" && ! -e $target ]]
        mv -T -- "$attempt/output" "$target"
        printf 'Sealed CAP replay %s %s\n' "$case" "$(date -Is)"
    else
        printf 'No closed CAP receipt for %s. Retained log at %s\n' "$case" "$attempt/replay.log" >&2
        failures=$((failures + 1))
    fi
    exec {case_lock}>&-
done
printf 'Finished CAP shard %s with %s incomplete outcomes\n' "$shard" "$failures"
(( failures == 0 ))
