#!/usr/bin/env bash
# Run the authorized two-round fold_clothes subset on the workstation 4090.
set -euo pipefail
umask 077
ulimit -c 0
base=/media/star/Work/Sim
p="$base/.delivery-20261201-stage/probe-2round"
repo="$base/projects/RoboDojo"
r="$p/workstation/pi05-probe-20261201"
legacy="$p/workstation/driver/farm_rollout_r1124.py"
sim=/home/star/miniconda3/envs/RoboDojo/bin/python
policy="$repo/XPolicyLab/policy/Pi_05/openpi/.venv/bin/python"
[[ $(realpath -e -- "$r") == "$r" && -x $sim && -x $policy && -s $legacy ]]
read -r sha _ < <(sha256sum "$r/plan.jsonl")
[[ $sha == 1be4a4ccb1429ffbdd4b603e7cb2da37fcb04c275f7d19bae39e9dd13aa20931 ]]
mapfile -t matches < <(compgen -G "$base/.rd-migration-20261125.*/wallx-*/http-materials-origin/seed/verified.json")
[[ ${#matches[@]} == 1 && -s ${matches[0]} ]]
export RD_PROBE_CAMERA_SEED=${matches[0]%/verified.json}
export PATH="$(dirname -- "$sim"):$PATH"
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}omniverse-content-production.s3.us-west-2.amazonaws.com"
export no_proxy="${no_proxy:+$no_proxy,}omniverse-content-production.s3.us-west-2.amazonaws.com"
export OMP_NUM_THREADS=4
mkdir -p "$r/logs"
exec 9>"$r/.workstation-fold.lock"
flock -n 9
mapfile -t groups < <(python3 -Bu - "$r/plan.jsonl" <<'PY'
from pathlib import Path
import json, sys
rows = [json.loads(line) for line in Path(sys.argv[1]).read_bytes().splitlines()]
indices = [i for i,row in enumerate(rows) if row['task']=='fold_clothes']
assert len(indices)==42 and sum(len(rows[i]['cells']) for i in indices)==330
assert {rows[i]['round'] for i in indices}=={'round-03','round-04'}
print(*indices,sep='\n')
PY
)
[[ ${#groups[@]} == 42 ]]
if [[ $# -gt 0 ]]; then
    [[ $# == 1 && $1 == --first-group ]]
    groups=("${groups[0]}")
fi
missing=$(python3 -Bu "$p/launcher/status.py" "$r" --tasks fold_clothes --missing-groups)
failures=0
for index in "${groups[@]}"; do
    [[ ",$missing," == *",$index,"* ]] || continue
    used=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)
    [[ $used =~ ^[0-9]+$ ]]
    while ((used > 18000)); do
        printf 'Waiting for workstation GPU capacity (%s MiB used)\n' "$used"
        sleep 45
        used=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)
        [[ $used =~ ^[0-9]+$ ]]
    done
    logfile="$r/logs/fold-group-$index.log"
    printf 'Workstation fold group %s, log %s\n' "$index" "$logfile"
    if ! python3 -Bu "$p/launcher/probe_rollout.py" run --workstation --group "$index" \
           --run "$r" --plan "$r/plan.jsonl" --suite "$base" --data "$base" --repo "$repo" \
           --sim-python "$sim" --policy-python "$policy" --legacy-driver "$legacy" --verify-python "$sim" \
           --verifier "$p/verify/probe_verify.py" --cell-timeout 1900 --pi05-memory-fraction 0.35 >>"$logfile" 2>&1; then
        printf 'Workstation fold group %s has incomplete cells. Preserving isolated attempts.\n' "$index" >&2
        ((failures += 1))
    fi
done
if ((failures)); then
    exit 1
fi
