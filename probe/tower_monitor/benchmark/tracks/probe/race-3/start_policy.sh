#!/usr/bin/env bash
set -euo pipefail
umask 077
entry=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
project=${SIM_PROJECT_ROOT:-/shared/home/hehexie/Projects/Sim}
data=${POLICY_DATA_ROOT:-${SIM_DATA_ROOT:-/shared/public/hehexie/Sim}}
source_root=${PI05_SOURCE:-$project/projects/RoboDojo}
policy_dir=$source_root/XPolicyLab/policy/Pi_05
python=${PI05_PYTHON:-$project/.venv-pi05/bin/python}
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$source_root:$source_root/XPolicyLab:$policy_dir/openpi/src:$policy_dir/openpi/packages/openpi-client/src"
if [[ ${1:-} == ready ]]; then
    exec "$python" -Bu "$entry/race3_rpc.py" ready "$2"
fi
mode=service
case ${1:-} in
    draw-benchmark|shared-observation-benchmark)
        mode=$1
        shift
        ;;
    *) [[ $# == 1 && $1 =~ ^[0-9]+$ ]] ;;
esac
cache=${RACE3_POLICY_CACHE:?Provide an isolated cache path}
export JAX_PLATFORMS=${JAX_PLATFORMS:-cuda}
if [[ $JAX_PLATFORMS != cpu ]]; then
    [[ -n ${CUDA_VISIBLE_DEVICES:-} && $CUDA_VISIBLE_DEVICES != *,* && $CUDA_VISIBLE_DEVICES != -1 ]]
fi
export RD_PI0_SAMPLES=1 XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.40}
export PI05_CHECKPOINT=${PI05_CHECKPOINT:-$data/pi05_ckpt/RoboDojo-sim-arx_x5-joint-0/59999}
tokenizer=${PI05_TOKENIZER:-$data/pi05_cache/big_vision/paligemma_tokenizer.model}
export XDG_CACHE_HOME="$cache" TMPDIR="$cache/tmp" OPENPI_DATA_HOME="$cache/openpi"
export HF_HOME="$cache/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCHINDUCTOR_CACHE_DIR="$cache/inductor" CUDA_CACHE_PATH="$cache/cuda"
mkdir -p -- "$TMPDIR" "$OPENPI_DATA_HOME/big_vision"
cached=$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model
if [[ ! -f $cached ]]; then
    cp -- "$tokenizer" "$cached"
fi
case $mode in
    draw-benchmark) exec "$python" -Bu "$entry/benchmark_action_draws.py" "$@" ;;
    shared-observation-benchmark) exec "$python" -Bu "$entry/benchmark_shared_observation.py" "$@" ;;
esac
if [[ ${RACE3_DIAGNOSTIC_POLICY:-0} == 1 ]]; then
    exec "$python" -Bu "$entry/diagnostic_policy.py" "$1"
fi
exec "$python" -Bu "$entry/race3_rpc.py" serve "$1"
