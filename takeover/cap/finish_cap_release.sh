#!/usr/bin/env bash
set -euo pipefail
umask 077
repair=/media/star/Work/Sim/.delivery-20261126-stage/repair
cap="$repair/cap-replay"
export PATH="/home/star/miniconda3/envs/RoboDojo/bin:$PATH" PYTHONPATH="$repair"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec 8>"$cap/finish.lock"
flock -n 8
nice -n 8 python -Bu "$cap/collect_cap.py" "$cap" "$cap/queue" --job 34439 --job 33376 --workers 4
while true; do
    if python3 -Bu "$cap/close_cap_review.py" "$cap/collected" "$cap/queue" --review "$cap/checks/visual-review.json"; then
        break
    else
        status=$?
        if ((status != 2)); then exit "$status"; fi
    fi
    sleep 55
done
for attempt in 1 2 3 4; do
    if bash "$cap/sync_cap_release.sh"; then exit 0; fi
    if ((attempt < 4)); then sleep 55; fi
done
exit 1
