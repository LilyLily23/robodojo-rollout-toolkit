#!/usr/bin/env bash
set -euo pipefail
umask 077
repair=/media/star/Work/Sim/.delivery-20261126-stage/repair
export PATH="/home/star/miniconda3/envs/RoboDojo/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec 9>"$repair/checks/gather.lock"
flock -n 9
last=-1
last_review=0
while true; do
    read -r current local_closed < <(python3 -B - "$repair" <<'PY'
from pathlib import Path
import json,sys
p=Path(sys.argv[1]); s=json.loads((p/'checks/replay-progress.json').read_bytes())
print(s['closed'],len(list((p/'local-validated/results').glob('*/*/rerender.json'))))
PY
)
    work=$((current + local_closed))
    now=$(date +%s)
    if ((work >= last+3 || now >= last_review+180 || current == 720)); then
        flags=()
        if ((current == 720)); then
            flags=(--final)
        fi
        if ! nice -n 7 python -Bu "$repair/recover_replays.py" "$repair" --collect-probes; then
            printf 'Recovery probes will be collected when the cluster connection is stable\n' >&2
        fi
        if nice -n 7 python -Bu "$repair/gather_replays.py" "$repair" --workers 5 --lanes 2 "${flags[@]}"; then
            last=$work
            last_review=$now
            if (( $(wc -l < "$repair/collected/qa.jsonl") == 720 )); then
                printf 'All replay records have been downloaded and audited\n'
                exit 0
            fi
        fi
    fi
    sleep 55
done
