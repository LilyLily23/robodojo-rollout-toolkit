#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
[[ $(hostname -s) == dev ]]
gpu=${1:?Supply the free dev GPU index}
[[ $gpu =~ ^[0-7]$ ]]
shift
[[ $# -ge 1 ]]
project="$HOME/Projects/Sim"
data=/shared/public/hehexie/Sim
run="$data/runs/repair-1126"
runtime="$project/runtime/repair-1126-v6"
local_lock="/tmp/rd-repair-1126-$UID"
mkdir -p -- "$local_lock"
[[ -O $local_lock && ! -L $local_lock && $(realpath -- "$local_lock") == "$local_lock" ]]
exec 9>"$local_lock/dev-gpu-$gpu.lock"
flock -n 9
logs="$run/dev-workers/v6-gpu-$gpu"
mkdir -p -- "$logs"
printf '%s\n' "$$" >"$logs/pid"
export RD_ROOT="$project/projects/RoboDojo"
export SIM_PYTHONPATH="$runtime:$RD_ROOT:$RD_ROOT/XPolicyLab:$data/v2/takeover_wallx/scripts:$data/v2/takeover_restore/bin"
export SIM_STATE_ROOT="$local_lock/kit-state" RD_REPAIR_MATERIAL_ROOT="$run/production/results"
export RD_OBS_SHRINK=1 RD_TKO_CAPTURE=1 RD_TKO_GARMENT_MATCH=order RD_TKO_WARM_HIDE=0 RD_TKO_SKIP_DONE=0
export RD_TKO_DRIFT_ONLY=0 RD_TKO_RESTORE_ONLY=0 RD_REPAIR_PROBE=0 OMP_NUM_THREADS=3
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}omniverse-content-production.s3.us-west-2.amazonaws.com"
export no_proxy="${no_proxy:+$no_proxy,}omniverse-content-production.s3.us-west-2.amazonaws.com"

for entry in "$@"; do
    case "$entry" in
        shard-*)
            shard=${entry#shard-}
            [[ $shard =~ ^[0-9]{1,2}$ ]]
            queue="$run/queue"
            profile=dlaa_after_restore
            listfile="$queue/$shard.list"
            ;;
        motion-[0-9]*)
            shard=${entry#motion-}
            [[ $shard =~ ^[0-9]{1,2}$ ]]
            profile=dlaa_after_restore_motion
            queue="$run/retry-queues/$profile-000"
            listfile="$queue/$shard.list"
            ;;
        motion-exact-bottles)
            profile=dlaa_after_restore_motion_exact
            queue="$run/retry-queues/$profile-001"
            listfile="$queue/0.list"
            ;;
        fluid-*)
            shard=${entry#fluid-}
            [[ $shard =~ ^[0-9]{1,2}$ ]]
            profile=dlaa_after_restore
            queue="$run/fluid-model-queue"
            listfile="$queue/$shard.list"
            ;;
        recovery-exact)
            queue="$run/retry-queues/dlaa_after_restore_exact-001"
            profile=dlaa_after_restore_exact
            listfile="$queue/0.list"
            ;;
        recovery-earlier)
            queue="$run/retry-queues/dlaa_after_restore_earlier-001"
            profile=dlaa_after_restore_earlier
            listfile="$queue/0.list"
            ;;
        *) printf 'Unexpected replay queue %s\n' "$entry" >&2; exit 2 ;;
    esac
    mapfile -t cases < "$listfile"
    for id in "${cases[@]}"; do
        [[ $id =~ ^[a-f0-9]{64}$ ]]
        if [[ -f $run/results/$profile/$id/rerender.json ]]; then
            continue
        fi
        current=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
        if [[ ! $current =~ ^[0-9]+$ ]] || ((current > 400)); then
            printf 'GPU %s is in use (%s MiB). The central queue owns the remaining inputs.\n' "$gpu" "$current"
            exit 0
        fi
        IFS=$'\t' read -r key task limit selector surface outdir <<<"$(python3 -B "$runtime/replay_entry.py" "$queue/$id.json" "$run" "$profile" "$logs")"
        [[ $key == "$id" && $outdir == "$run/results/$profile/$key" ]]
        mkdir -p -- "$outdir"
        exec {case_lock}>"$outdir/.replay.lock"
        if flock -n "$case_lock" && [[ ! -f $outdir/rerender.json ]]; then
            export RD_REPAIR_RENDER="$profile"
            export ROBODOJO_EVAL_ROOT="$logs/eval-$id" ROBODOJO_RUN_ID="repair1126_dev_${gpu}_${id:0:12}"
            export RD_TKO_RESET_MARKER="$logs/reset-$id"
            flags=()
            if [[ $surface == 1 ]]; then flags=(--estimate-fluid-velocity --refresh-surface); fi
            printf '%s %s %s %s\n' "$(date -Is)" "$key" "$task" "$profile"
            if ! timeout --kill-after=30s 2100s "$project/runtime/sim/run.sh" --dev-gpu "$gpu" "$runtime/repair_driver.py" \
                --headless --enable_cameras --mode restore --rerender --server 1 --task "$task" \
                --L "$limit" --selector "$selector" --cells-file "$logs/$key.cells" \
                --rerender-manifest "$logs/$key.manifest" --out "$outdir/root" "${flags[@]}" >"$logs/$key.log" 2>&1; then
                printf 'Dev launch did not close %s, retaining its log\n' "$key" >&2
            fi
            if ! python3 -B "$runtime/replay_entry.py" --close "$outdir" "$outdir/root/$task/selector$selector" "$key"; then
                printf 'The central queue will retry %s\n' "$key" >&2
            fi
        fi
        exec {case_lock}>&-
    done
done
printf 'Configured dev GPU %s completed its replay list\n' "$gpu"
