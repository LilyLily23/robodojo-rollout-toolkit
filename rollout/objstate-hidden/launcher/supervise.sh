#!/usr/bin/env bash
# Monitor, retry incomplete cells, and deliver exactly the two requested rounds.
set -euo pipefail
umask 077
work=/media/star/Work/Sim/.delivery-20261201-stage/probe-2round
run="$work/workstation/pi05-probe-20261201"
r=/shared/public/hehexie/Sim/runs/pi05-probe-20261201
ssh=(ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=9 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 gpu)
exec 8>"$work/supervisor.lock"
flock -n 8
restarts=0
last_completed=-1
last_indexes=''
while true; do
    printf '\n%s\n' "$(date -Is)"
    "${ssh[@]}" "bash '$r/tools/capture-v6/launcher/retry_slurm.sh'" || printf 'Slurm retry check failed\n' >&2
    if ! bash "$work/launcher/publish_ready_rounds.sh"; then
        printf 'Round publication check will retry with checksums\n' >&2
        bash "$work/launcher/publish_ready_rounds.sh" --checksum || printf 'Checksum retry failed\n' >&2
    fi
    if [[ -f $work/round-03.published.json || -f $work/round-04.published.json ]]; then
        index_state=$(python3 -Bu - "$work" <<'PY'
from pathlib import Path
import sys
print(*(p.name for p in sorted(Path(sys.argv[1]).glob('round-0[34].published.json'))))
PY
)
        if [[ $index_state != "$last_indexes" ]] && python3 -Bu "$work/launcher/update_delivery.py"; then
            last_indexes=$index_state
        fi
        if [[ $last_indexes == 'round-03.published.json round-04.published.json' ]]; then
            exit 0
        fi
    fi
    stats=$(python3 -Bu "$work/launcher/status.py" "$run" --tasks fold_clothes)
    completed=$(python3 -Bu -c 'import json,sys; print(sum(data["fold_clothes"].get("complete",0) for data in json.load(sys.stdin)["rounds"].values()))' <<<"$stats")
    printf 'Workstation fold cells: %s/330\n' "$completed"
    if ((completed > last_completed)); then
        restarts=0
        last_completed=$completed
    fi
    if ((completed < 330 && restarts < 3)) && flock -n "$run/.workstation-fold.lock" true; then
        ((restarts += 1))
        bash "$work/launcher/workstation_fold.sh" >>"$run/logs/fold-restarts.log" 2>&1 8>&- &
        printf 'Workstation worker restarted as PID %s\n' "$!"
    fi
    for _ in {1..5}; do
        sleep 60
    done
done
