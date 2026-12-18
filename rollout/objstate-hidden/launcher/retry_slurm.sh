#!/usr/bin/env bash
# Requeue unfinished canonical groups after all submitted arrays for a task exit.
set -euo pipefail
umask 077
r=/shared/public/hehexie/Sim/runs/pi05-probe-20261201
p="$HOME/Projects/Sim/.venv-raw-20261201-sim62/bin/python"
read -r sha _ < <(sha256sum "$r/plan.jsonl")
[[ $sha == 1be4a4ccb1429ffbdd4b603e7cb2da37fcb04c275f7d19bae39e9dd13aa20931 ]]
exec 9>"$r/submissions/retry.lock"
flock -n 9
for item in build_tower:capture-v3 put_bottles_into_dustbin:capture-v3 stack_bowls:capture-v3 \
            pour_liquid_into_cup:capture-v6 make_kong:capture-v7; do
    task=${item%:*}
    l="$r/tools/${item#*:}"
    file="$r/submissions/$task.jobid"
    if [[ $task == put_bottles_into_dustbin && ! -s $file ]]; then
        file="$r/submissions/bottles.jobid"
    fi
    [[ -s $file ]]
    mapfile -t jobs < "$file"
    for record in "${jobs[@]}"; do
        job=${record%;*}
        [[ $job =~ ^[0-9]+$ ]]
        ids=$(squeue -h -j "$job" -o '%i' 2>&1) || {
            if [[ $ids != *'Invalid job id specified'* ]]; then
                printf '%s\n' "$ids" >&2
                exit 1
            fi
            ids=''
        }
        [[ -z $ids ]] || continue 2
        state=$(sacct -X -n -P -j "$job" -o State)
        [[ -n $state ]] || continue 2
    done
    groups=$(python3 -Bu "$r/tools/capture-v3/launcher/status.py" "$r" --tasks "$task" --missing-groups)
    [[ -n $groups ]] || continue
    if ((${#jobs[@]} >= 4)); then
        printf 'Retry limit reached for %s. Incomplete groups %s\n' "$task" "$groups" >&2
        continue
    fi
    unset RD_PROBE_DEFER_MAHJONG_IK
    fraction=0.40
    case "$task" in
        make_kong) export RD_PROBE_DEFER_MAHJONG_IK=1; time_limit=02:00:00; time_min=01:00:00 ;;
        pour_liquid_into_cup) time_limit=01:45:00; time_min=00:55:00 ;;
        put_bottles_into_dustbin) time_limit=01:30:00; time_min=00:50:00; fraction=0.275 ;;
        stack_bowls) time_limit=01:40:00; time_min=00:55:00; fraction=0.275 ;;
        *) time_limit=01:40:00; time_min=00:55:00 ;;
    esac
    job=$(sbatch --parsable --nodelist=node2,node3,node4,node5 --job-name="rd-probe2-retry-${task:0:11}" \
                 --gres=shard:14 --array="$groups%4" --time="$time_limit" --time-min="$time_min" --output="$r/logs/production-%A_%a.out" \
                 "$l/launcher/worker.sbatch" "$l/launcher" --run "$r" --plan "$r/plan.jsonl" \
                 --sim-python "$p" --verify-python "$p" --verifier "$l/verify/probe_verify.py" \
                 --cell-timeout 1700 --pi05-memory-fraction "$fraction")
    printf '%s\n' "$job" >> "$file"
    printf 'Retrying %s groups %s as Slurm %s\n' "$task" "$groups" "$job"
done
