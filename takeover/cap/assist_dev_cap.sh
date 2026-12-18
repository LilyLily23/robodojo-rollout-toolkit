#!/usr/bin/env bash
set -euo pipefail
umask 077
[[ $(hostname -s) == dev ]]
gpu=${1:?Select an idle development GPU}
shift
[[ $gpu =~ ^[0-7]$ && $# -ge 1 ]]
run=/shared/public/hehexie/Sim/runs/cap-replay-1126
runtime="$HOME/Projects/Sim/runtime/cap-replay-1126-v2"
export CAP_REPLAY_DEV_GPU="$gpu" CAP_RESULT_SET=production-results
for item in "$@"; do
    IFS=: read -r queue shard <<<"$item"
    [[ $queue == tower-queue || $queue == other-queue ]]
    [[ $shard =~ ^[0-9]{1,2}$ && -s $run/$queue/$shard.list ]]
    for attempt in 1 2 3 4; do
        memory=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
        [[ $memory =~ ^[0-9]+$ ]]
        if ((memory < 150)); then break; fi
        if ((attempt == 4)); then
            printf 'GPU %s has %s MiB in use. Slurm retains remaining CAP cases.\n' "$gpu" "$memory"
            exit 0
        fi
        sleep 12
    done
    if ! nice -n 10 bash "$run/cap_production_dev.sbatch" "$runtime" "$run/$queue" "$shard"; then
        printf 'Slurm retains incomplete CAP cases in %s/%s.\n' "$queue" "$shard" >&2
    fi
done
