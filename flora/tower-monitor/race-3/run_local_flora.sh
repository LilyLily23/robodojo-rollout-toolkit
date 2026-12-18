#!/usr/bin/env bash
# Run only the two approved source-matched original FLORA offline episodes on one assigned GPU.
set -euo pipefail
umask 077
track=$(realpath "$(dirname "$0")")
checkpoint=$(realpath -e "${1:?Pass the verified original FLORA snapshot}")
bundle=$(realpath -e "${2:?Pass the matched-source two-episode bundle}")
output=$(realpath -m "${3:?Pass a new output directory}")
shift 3
: "${CUDA_VISIBLE_DEVICES:?Select one explicitly allocated device}"
: "${TOWER_FLORA_GPU_GIB:=37}"
: "${TOWER_FLORA_CPU_GIB:=44}"
: "${TOWER_FLORA_LOCAL_PYTHON:=/home/star/miniconda3/envs/wallx/bin/python}"
: "${TOWER_FLORA_LOCAL_TRANSFORMERS:=/tmp/tower-vlm-sources-qjy2txob/runtime}"
: "${TOWER_FLORA_LOCAL_DEPS:=$track/work/flora-deps}"
[[ "$CUDA_VISIBLE_DEVICES" != *,* && ! -e "$output" && -f "$checkpoint/verified-sha256.json" ]]
[[ $# -eq 0 || ( $# -eq 2 && ( "$1" == --max-windows || "$1" == --resume-from ) ) ]]
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$TOWER_FLORA_LOCAL_TRANSFORMERS:$TOWER_FLORA_LOCAL_DEPS"
export TOWER_RACE3_JOB_ID=${TOWER_RACE3_JOB_ID:-$(hostname)-flora-27b-$$}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
printf 'Started %s job=%s gpu_weight_memory=%sGiB cpu_weight_memory=%sGiB\n' \
  "$(date -Is)" "$TOWER_RACE3_JOB_ID" "$TOWER_FLORA_GPU_GIB" "$TOWER_FLORA_CPU_GIB"
nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free,driver_version --format=csv,noheader
sha256sum -- "$checkpoint/verified-sha256.json" "$bundle/"{jobs.jsonl,input-provenance.json} "$track/flora_local_dense.py"
"$TOWER_FLORA_LOCAL_PYTHON" -B "$track/flora_local_dense.py" "$checkpoint" "$bundle" "$output" \
  --gpu-gib "$TOWER_FLORA_GPU_GIB" --cpu-gib "$TOWER_FLORA_CPU_GIB" "$@" --ids T-537EBB74 T-63AB3B38
(cd "$output" && sha256sum -- calls.jsonl started-calls.jsonl dense.jsonl summary.json > receipt.sha256)
printf 'Original FLORA window requests stopped at %s\n' "$(date -Is)"
