#!/usr/bin/env bash
#SBATCH --job-name=rd-r1124-smoke
#SBATCH --gres=shard:6
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:18:00

set -euo pipefail
work=${SIM_PROJECT_ROOT:-$HOME/Projects/Sim}
data=${SIM_DATA_ROOT:-/shared/public/hehexie/Sim}
export SIM_DATA_ROOT="$data"
output=${1:?Supply a separate absolute output directory}
[[ $output == /* ]]
source_episode="$data/v2/farm_r1124/clean1/fold_clothes/selector0/layout12"
mkdir -p -- "$output"

export RD_TKO_RESTORE_ONLY=1
export RD_TKO_CAPTURE=1
export RD_TKO_CAPTURE_CHECK4=1
export RD_TKO_GARMENT_MATCH=order
srun --ntasks=1 "$work/runtime/run-r1124.sh" takeover \
    --task fold_clothes --selector 0 --layout 12 --t 0.346 --L 500 --server 6099 \
    --traj "$source_episode/traj.npz" --restore-objstate "$source_episode/objstate.npz" \
    --restore-step 198 --out "$output"

"$work/.venv-sim/bin/python" -B - "$output" <<'PY'
from pathlib import Path
import hashlib
import json
import sys

root = Path(sys.argv[1])
files = list(root.glob('fold_clothes/selector0/layout12/t*/*_objstate_takeover.npz'))
if len(files) != 1:
    raise SystemExit(f'Expected one new takeover capture, found {len(files)} under {root}')
path = files[0]
sidecar = json.loads(path.with_suffix('.json').read_text())
with path.open('rb') as stream:
    assert hashlib.file_digest(stream, 'sha256').hexdigest() == sidecar['sha256']
assert sidecar['capture_status'] == 'ok', sidecar['capture_status']
print('FOLD_RESTORE_CAPTURE_OK', path, sidecar['capture_status'], sidecar['sha256'])
PY
