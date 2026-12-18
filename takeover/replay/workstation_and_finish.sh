#!/usr/bin/env bash
set -euo pipefail
repair=/media/star/Work/Sim/.delivery-20261126-stage/repair
python_bin=/home/star/miniconda3/envs/RoboDojo/bin/python
assist="$repair/assist_local_replays.py"
export RD_LOCAL_REPLAY_VERSION=6 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
workers=()
cleanup() {
    for worker in "${workers[@]}"; do
        if kill -0 "$worker" 2>/dev/null; then kill "$worker" 2>/dev/null || true; fi
    done
}
trap cleanup EXIT
"$python_bin" -Bu "$assist" "$repair" 99 98 97 96 95 94 --upload-only &
workers+=("$!")
"$python_bin" -Bu "$assist" "$repair" 39 15 74 26 72 66 43 67 68 93 92 91 90 89 88 &
workers+=("$!")
bash "$repair/finish_reviewed_delivery.sh"
