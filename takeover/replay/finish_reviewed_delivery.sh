#!/usr/bin/env bash
set -euo pipefail
umask 077
base=/media/star/Work/Sim
baseline="$base/.delivery-20261126-stage"
repair="$baseline/repair"
assembled="$base/.delivery-20261126-repaired"
export PATH="/home/star/miniconda3/envs/RoboDojo/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec 9>"$repair/checks/finish-release.lock"
flock -n 9
revision="$base/.delivery-20261126-reviewed-v2"
if [[ -f $revision/activation.json ]]; then
    local_receipt=$(PYTHONPATH="$baseline/scripts" python -Bu "$repair/revise_vla_release.py" "$base" check)
    a100_base=/mnt/public/hhx/Sim
    a100_revision="$a100_base/.delivery-20261126-reviewed-v2"
    a100_receipt=$(ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=9 \
        -o ServerAliveInterval=12 -o ServerAliveCountMax=2 -p 41275 root@113.56.214.18 \
        "python3 -EBu '$a100_revision/scripts/revise_vla_release.py' '$a100_base' check")
    [[ $local_receipt == "$a100_receipt" ]]
    printf '%s\nPublished 1126 and verified both complete receipts\n' "$local_receipt"
    exit 0
fi
while true; do
    status=$(python -B - "$repair" <<'PY'
from pathlib import Path
import json,sys
p=Path(sys.argv[1]); state=json.loads((p/'checks/replay-progress.json').read_bytes())
qa=p/'collected/qa.jsonl'
reviewed={row['id']:row for row in map(json.loads,qa.read_bytes().splitlines())} if qa.is_file() else {}
expected={r['id'] for r in map(json.loads,(p.parent/'catalog/accepted.jsonl').read_bytes().splitlines())}
moving={r['id'] for r in json.loads((p/'checks/vla-anchor-nonstationary.json').read_bytes())}
new_motion=all('/dlaa_after_restore_motion' in (reviewed.get(key,{}).get('rerender_json') or '') for key in moving)
ready=(state['sources']==len(expected)==720 and reviewed.keys()==expected and new_motion
       and all(row.get('verified_terminal') for row in reviewed.values()))
exhausted=bool(state.get('exhausted', False))
print('ready' if ready else 'infra-exhausted' if exhausted else 'pending')
PY
)
    case $status in
        ready) break ;;
        infra-exhausted) printf 'Slurm retries left some sources without replay receipts\n' >&2; exit 1 ;;
        pending) sleep 55 ;;
        *) printf 'Unexpected replay status %s\n' "$status" >&2; exit 1 ;;
    esac
done
exec 8>"$repair/checks/gather.lock"
flock -x 8
if [[ ! -s $repair/checks/recovery-complete.json ]]; then
    nice -n 7 python -Bu "$repair/recover_replays.py" "$repair"
fi
qa="$repair/collected/qa.jsonl"
if [[ ! -s $assembled/checks/SEALED-PLAN.jsonl ]]; then
    if [[ -d $assembled && -n $(ls -A -- "$assembled") ]]; then
        archive="$base/.delivery-20261126-repaired-aborted-$(date +%Y%m%dT%H%M%S%z)"
        [[ $(realpath -- "$assembled") == "$assembled" && $(realpath -m -- "$archive") == "$archive" && ! -e $archive ]]
        mv -T -- "$assembled" "$archive"
    fi
    (
        umask 022
        nice -n 7 python -Bu "$repair/rebuild/rebuild_delivery.py" --qa "$qa" \
            --results-root "$repair/collected" --output "$assembled" --cutoff 2026-11-26T16:19:59+08:00 \
            --risk-map "$repair/checks/risk-map.jsonl" --verify-media 5
    )
fi
for attempt in 1 2 3 4; do
    if bash "$repair/sync_reviewed_release.sh"; then
        printf 'Published 1126 and verified both complete receipts\n'
        exit 0
    fi
    if ((attempt < 4)); then
        sleep 55
    fi
done
printf 'The reviewed bundle is sealed. The synchronization or publication failed repeatedly.\n' >&2
exit 1
