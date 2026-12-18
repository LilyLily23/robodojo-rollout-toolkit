#!/usr/bin/env bash
# Run on the existing A100 host after selecting a free GPU, or inside a GPU allocation.
set -euo pipefail
umask 077
track=$(realpath "$(dirname "$0")")
manifest=${1:?Pass the neutral head-camera manifest}
output=${2:?Pass a new output directory}
shift 2
: "${CUDA_VISIBLE_DEVICES:?Select one allocated A100 before starting}"
if [[ "$CUDA_VISIBLE_DEVICES" == *,* ]]; then
    printf '%s\n' 'Select exactly one A100.' >&2
    exit 2
fi

if [[ -z ${SLURM_JOB_ID:-} ]]; then
    allocation=$(nvidia-smi --id "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used --format=csv,noheader,nounits)
    if (( allocation > 512 )); then
        printf 'Selected GPU already has %s MiB allocated.\n' "$allocation" >&2
        exit 2
    fi
fi
flora_code=${TOWER_FLORA_CODE:-/root/flora_work/Flora}
flora_python=${TOWER_FLORA_PYTHON:-/root/flora_work/flora-venv/bin/python}
flora_weights=${TOWER_FLORA_WEIGHTS:-/mnt/public/_flora_scratch/flora_cache/hub/models--nvidia--Flora-Rewarder/snapshots/031299e46e452fc0cedb4e0975eb9fa95fc37783}
export CUDA_HOME=${TOWER_FLORA_CUDA:-/mnt/public/conda/envs/self_forcing}
export PATH="$CUDA_HOME/bin:$PATH"
export LIBRARY_PATH="$CUDA_HOME/lib:$CUDA_HOME/lib/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}"
export CPATH="$CUDA_HOME/targets/x86_64-linux/include:$CUDA_HOME/include${CPATH:+:$CPATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TOWER_RACE_JOB_ID=${TOWER_RACE_JOB_ID:-$(hostname)-a100-$$}
run_cache="$output.runtime"
mkdir "$run_cache"
export XDG_CACHE_HOME="$run_cache/xdg" VLLM_CACHE_ROOT="$run_cache/vllm" TRITON_CACHE_DIR="$run_cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$run_cache/inductor" CUDA_CACHE_PATH="$run_cache/cuda"
export HF_HOME="$run_cache/hf" PYTHONDONTWRITEBYTECODE=1
# vLLM uses Unix-domain sockets under TMPDIR. Keep the pathname short.
export TMPDIR=$(mktemp -d /tmp/t170.XXXXXX)
printf 'job_id=%s\n' "$TOWER_RACE_JOB_ID"
nvidia-smi --id "$CUDA_VISIBLE_DEVICES" --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
exec "$flora_python" -B "$track/replay.py" "$manifest" --out-dir "$output" --method flora-terminal \
    --code-root "$flora_code" --checkpoint "$flora_weights" "$@"
