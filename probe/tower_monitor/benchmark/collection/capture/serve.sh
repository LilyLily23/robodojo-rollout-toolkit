#!/usr/bin/env bash
set -euo pipefail
umask 077

capture=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
project=${SIM_PROJECT_ROOT:-/shared/home/hehexie/Projects/Sim}
data=${POLICY_DATA_ROOT:-${SIM_DATA_ROOT:-/shared/public/hehexie/Sim}}
source_root=${PI05_SOURCE:-$project/projects/RoboDojo}
policy_dir=$source_root/XPolicyLab/policy/Pi_05
python=${PI05_PYTHON:-$project/.venv-pi05/bin/python}

case ${1:-} in
    -h|--help|'')
        printf 'Usage: %s PORT\n       %s ready PORT\n       %s compare [--obs OBS.npz] [--max-abs DELTA]\n' "$0" "$0" "$0"
        exit 0
        ;;
    serve|ready|compare) mode=$1; shift ;;
    *) mode=serve ;;
esac

export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$source_root:$source_root/XPolicyLab:$policy_dir/openpi/src:$policy_dir/openpi/packages/openpi-client/src"
if [[ $mode == ready ]]; then
    exec "$python" -Bu "$capture/server.py" ready "$@"
fi
if [[ $mode == serve && ( $# != 1 || ! $1 =~ ^[0-9]{1,5}$ || $((10#$1)) -lt 1 || $((10#$1)) -gt 65535 ) ]]; then
    printf 'Supply one valid TCP port in [1, 65535].\n' >&2
    exit 2
fi
if [[ -z ${CUDA_VISIBLE_DEVICES:-} || $CUDA_VISIBLE_DEVICES == *,* || $CUDA_VISIBLE_DEVICES == -1 ]]; then
    printf 'Supply exactly one allocated GPU in CUDA_VISIBLE_DEVICES.\n' >&2
    exit 2
fi
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.40}
export PI05_CHECKPOINT=${PI05_CHECKPOINT:-$data/pi05_ckpt/RoboDojo-sim-arx_x5-joint-0/59999}
tokenizer=${PI05_TOKENIZER:-$data/pi05_cache/big_vision/paligemma_tokenizer.model}
if [[ ! -s $tokenizer ]]; then
    printf 'Tokenizer unavailable at %s\n' "$tokenizer" >&2
    exit 2
fi
cache=${CAPTURE_POLICY_CACHE:-${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/tower-pi05-capture-${UID}-${SLURM_JOB_ID:-local}}
mkdir -p -- "$cache"
cache=$(realpath -- "$cache")
export XDG_CACHE_HOME="$cache" TMPDIR="$cache/tmp" OPENPI_DATA_HOME="$cache/openpi"
export HF_HOME="$cache/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TRITON_CACHE_DIR="$cache/triton" TORCHINDUCTOR_CACHE_DIR="$cache/inductor" CUDA_CACHE_PATH="$cache/cuda"
mkdir -p -- "$TMPDIR" "$OPENPI_DATA_HOME/big_vision"
cached=$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model
(
    flock 9
    if [[ -L $cached ]] || ! cmp -s -- "$tokenizer" "$cached"; then
        # OpenPI resolves the cached path and requires it to remain inside its cache.
        cp --remove-destination -- "$tokenizer" "$cached"
    fi
) 9>"$OPENPI_DATA_HOME/.prepare.lock"
exec "$python" -Bu "$capture/server.py" "$mode" "$@"
