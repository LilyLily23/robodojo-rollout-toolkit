#!/usr/bin/env bash
# Run with one visible CUDA device and an existing verified OmniJev runtime.
set -euo pipefail
umask 077
track=$(realpath "$(dirname "$0")")
manifest=${1:?Pass the neutral head-camera manifest}
output=$(realpath -m "${2:?Pass a new output directory}")
method=${3:?Pass omni-base, omni-fla, or omni-single}
shift 3
: "${TOWER_OMNI_ASSETS:?Point to the read-only OmniJev assets directory}"
: "${TOWER_OMNI_PYTHON:?Point to the validated Torch and PyAV Python interpreter}"
if [[ -n ${TOWER_OMNI_DEPS:-} ]]; then
    export PYTHONPATH="$TOWER_OMNI_DEPS${PYTHONPATH:+:$PYTHONPATH}"
fi
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TOWER_RACE_JOB_ID=${TOWER_RACE_JOB_ID:-$(hostname)-omni-$$}
run_cache="$output.runtime"
mkdir "$run_cache"
export XDG_CACHE_HOME="$run_cache/xdg" TRITON_CACHE_DIR="$run_cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$run_cache/inductor" CUDA_CACHE_PATH="$run_cache/cuda"
export HF_HOME="$run_cache/hf" TMPDIR="$run_cache/tmp"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME/torch" "$CUDA_CACHE_PATH"
printf 'job_id=%s\n' "${SLURM_JOB_ID:-$TOWER_RACE_JOB_ID}"
(
    cd "$TOWER_OMNI_ASSETS"
    sha256sum -c "$track/evidence/omnijev-assets.sha256"
)
sha256sum "$manifest"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
exec "$TOWER_OMNI_PYTHON" -B "$track/replay.py" "$manifest" --out-dir "$output" --method "$method" \
    --code-root "$TOWER_OMNI_ASSETS/code" --checkpoint "$TOWER_OMNI_ASSETS/adapter" \
    --base-checkpoint "$TOWER_OMNI_ASSETS/base" "$@"
