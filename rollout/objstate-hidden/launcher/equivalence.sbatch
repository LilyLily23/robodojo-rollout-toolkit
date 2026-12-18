#!/usr/bin/env bash
#SBATCH --job-name=rd-probe2-equivalence
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=28G
#SBATCH --time=00:25:00

set -euo pipefail
umask 077
ulimit -c 0
launch=${1:?Supply campaign runtime path}
[[ $launch = /* && -f $launch/launcher/equivalence.py ]]
[[ -n ${CUDA_VISIBLE_DEVICES:-} && $CUDA_VISIBLE_DEVICES != *,* ]]
root="$HOME/Projects/Sim"
repo="$root/projects/RoboDojo"
policy="$repo/XPolicyLab/policy/Pi_05"
data=/shared/public/hehexie/Sim
checkpoint="$data/pi05_ckpt/RoboDojo-sim-arx_x5-joint-0/59999"
export PYTHONPATH="$repo:$repo/XPolicyLab:$policy/openpi/src:$policy/openpi/packages/openpi-client/src:$launch"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENPI_DATA_HOME="$data/pi05_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_MEM_FRACTION=0.40
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
if [[ ${2:-} == profile ]]; then
    export XLA_PYTHON_CLIENT_PREALLOCATE=false
    profiles="$(dirname -- "$launch")/../logs/action-profile-${SLURM_JOB_ID:?}"
    mkdir -p -- "$profiles"
    for item in stock-a:stock capture-a:capture stock-b:stock capture-b:capture; do
        "$root/.venv-pi05/bin/python" -Bu "$launch/launcher/equivalence.py" "$repo" "$checkpoint" \
            --profile "${item#*:}" --profile-output "$profiles/${item%:*}.npz"
    done
    "$root/.venv-pi05/bin/python" -Bu - "$profiles" <<'PY'
from itertools import combinations
from pathlib import Path
import json, sys
import numpy as np
paths = sorted(Path(sys.argv[1]).glob('*.npz'))
for a, b in combinations(paths, 2):
    with np.load(a) as x, np.load(b) as y:
        print(json.dumps({'runs': [a.stem, b.stem], 'deltas': {k: float(np.max(np.abs(x[k]-y[k])))
              for k in ('native', 'actions')}}))
PY
else
    exec "$root/.venv-pi05/bin/python" -Bu "$launch/launcher/equivalence.py" "$repo" "$checkpoint" --cases "${2:-1}"
fi
