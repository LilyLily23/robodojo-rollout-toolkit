#!/usr/bin/env bash
#SBATCH --job-name=rd-1126-replay
#SBATCH --gres=shard:3
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
set -euo pipefail
umask 077
ulimit -c 0
runtime=${1:?Supply the isolated replay runtime}
run=${2:?Supply the replay run}
queue=${3:?Supply the queue directory}
profile=${4:-fxaa16}
project=${SIM_PROJECT_ROOT:-$HOME/Projects/Sim}
data=${SIM_DATA_ROOT:-/shared/public/hehexie/Sim}
shard=${SLURM_ARRAY_TASK_ID:?Submit this script as a Slurm array}
[[ ( $runtime == "$project/runtime/repair-1126-v3" || $runtime == "$project/runtime/repair-1126-v4" || $runtime == "$project/runtime/repair-1126-v5" || $runtime == "$project/runtime/repair-1126-v6" ) && $run == "$data/runs/repair-1126" && $queue == "$run/"* ]]
[[ -n ${CUDA_VISIBLE_DEVICES:-} && $CUDA_VISIBLE_DEVICES != *,* ]]
export RD_ROOT="$project/projects/RoboDojo"
export SIM_PYTHONPATH="$runtime:$RD_ROOT:$RD_ROOT/XPolicyLab:$data/v2/takeover_wallx/scripts:$data/v2/takeover_restore/bin"
export RD_OBS_SHRINK=1 RD_TKO_GARMENT_MATCH=order RD_TKO_WARM_HIDE=0 RD_TKO_CAPTURE=1
export RD_TKO_DRIFT_ONLY=0 RD_TKO_RESTORE_ONLY=0 RD_TKO_SKIP_DONE=0
export RD_REPAIR_RENDER="$profile" OMP_NUM_THREADS=4
scratch="/tmp/rd-repair-1126-$UID"
mkdir -p -- "$scratch"
[[ -O $scratch && -d $scratch && ! -L $scratch && $(realpath -- "$scratch") == "$scratch" ]]
export SIM_STATE_ROOT="$scratch/kit-state"
export RD_REPAIR_MATERIAL_ROOT="$run/production/results"
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}omniverse-content-production.s3.us-west-2.amazonaws.com"
export no_proxy="${no_proxy:+$no_proxy,}omniverse-content-production.s3.us-west-2.amazonaws.com"
[[ $queue != "$run/canary" ]] || export RD_REPAIR_PROBE=1
logs="$run/logs/${SLURM_ARRAY_JOB_ID}_$shard"
mkdir -p -- "$logs"
mapfile -t entries < "$queue/$shard.list"
failures=0
for cell in "${entries[@]}"; do
    IFS=$'\t' read -r key task limit selector surface outdir <<<"$(python3 -B "$runtime/replay_entry.py" "$queue/$cell.json" "$run" "$profile" "$logs")"
    if [[ -f $outdir/rerender.json ]]; then
        printf 'Completed %s\n' "$key"
        continue
    fi
    mkdir -p -- "$outdir"
    exec {cell_lock}>"$outdir/.replay.lock"
    if ! flock -n "$cell_lock"; then
        printf 'Running %s on another worker\n' "$key"
        failures=$((failures + 1))
        exec {cell_lock}>&-
        continue
    fi
    export ROBODOJO_EVAL_ROOT="$logs/eval-$key" ROBODOJO_RUN_ID="repair1126_${SLURM_ARRAY_JOB_ID}_${shard}_${key:0:12}"
    export RD_TKO_RESET_MARKER="$logs/reset-$key"
    flags=()
    if [[ $surface == 1 ]]; then
        flags=(--estimate-fluid-velocity --refresh-surface)
    fi
    printf 'Start %s %s %s %s\n' "$key" "$task" "$profile" "$(date -Is)"
    if [[ ! -f $outdir/rerender.json ]]; then
        if ! timeout --kill-after=30s 2100s "$project/runtime/sim/run.sh" "$runtime/repair_driver.py" \
            --headless --enable_cameras --mode restore --rerender --server 1 --task "$task" \
            --L "$limit" --selector "$selector" --cells-file "$logs/$key.cells" \
            --rerender-manifest "$logs/$key.manifest" --out "$outdir/root" "${flags[@]}" \
            >"$logs/$key.log" 2>&1; then
            printf 'Driver exit on %s. See %s/%s.log\n' "$key" "$logs" "$key" >&2
        fi
        receipt="$outdir/root/$task/selector$selector"
        if [[ $profile == frozen_probe ]]; then
            if ! compgen -G "$receipt/layout*/t*/frozen/probe.json" >/dev/null; then
                failures=$((failures + 1))
            fi
        elif ! python3 -B "$runtime/replay_entry.py" --close "$outdir" "$receipt" "$key"; then
            failures=$((failures + 1))
        fi
    fi
    exec {cell_lock}>&-
done
printf 'Finished replay shard %s with %s missing receipts\n' "$shard" "$failures"
((failures == 0))
