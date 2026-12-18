#!/usr/bin/env bash
# Replay a frozen visual candidate from neutral camera indices.
set -euo pipefail
umask 077
track=$(realpath "$(dirname "$0")")
candidate=$(realpath -e "${1:?Pass a frozen DINO candidate directory}")
output=$(realpath -m "${2:?Pass a new neutral result directory}")
shift 2
(( $# >= 1 ))
: "${TOWER_DINO_RUNTIME_PYTHON:=/home/star/miniconda3/envs/wallx/bin/python}"
: "${TOWER_DINO_FIT_PYTHON:=/home/star/miniconda3/envs/RoboDojo/bin/python}"
: "${TOWER_DINO_WEIGHTS:=/home/star/.cache/torch/hub/checkpoints/dinov2_vitl14_pretrain.pth}"
: "${TOWER_DINO_SOURCE:=/home/star/.cache/torch/hub/facebookresearch_dinov2_main}"
: "${CUDA_VISIBLE_DEVICES:?Use exactly one allocated CUDA device}"
[[ "$CUDA_VISIBLE_DEVICES" != *,* && ! -e "$output" && ! -L "$output" ]]
export OMP_NUM_THREADS=${TOWER_DINO_THREADS:-2} OPENBLAS_NUM_THREADS=${TOWER_DINO_THREADS:-2}
export MKL_NUM_THREADS=${TOWER_DINO_THREADS:-2} PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOWER_RACE3_JOB_ID=${TOWER_RACE3_JOB_ID:-${SLURM_JOB_ID:-$(hostname)-dino-frozen-$$}}
(cd "$track" && sha256sum -c "$candidate/source-sha256.txt")
mapfile -t config < <("$TOWER_DINO_RUNTIME_PYTHON" -B - "$candidate/frozen.json" "$TOWER_DINO_SOURCE" "$TOWER_DINO_WEIGHTS" <<'PY'
import hashlib, json, sys
from pathlib import Path

config, source, checkpoint = map(Path, sys.argv[1:])
data = json.loads(config.read_text())
if data['schema'] != 'tower_race3_frozen_vision/v1':
    raise ValueError('Unknown candidate schema')

def digest(path):
    check = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            check.update(chunk)
    return check.hexdigest()

if digest(checkpoint) != data['model_weights_sha256']:
    raise ValueError('Changed DINOv2 weight artifact')
for name, value in data['model_code_sha256'].items():
    if digest(source / name) != value:
        raise ValueError(f'Changed upstream model script: {name}')
print(data['family'])
print(data['encoder_stride_steps'])
PY
)
[[ ${#config[@]} -eq 2 && "${config[1]}" =~ ^[1-9][0-9]*$ ]]
mkdir -- "$output"
printf 'Started %s job_id=%s family=%s\n' "$(date -Is)" "$TOWER_RACE3_JOB_ID" "${config[0]}"
sha256sum -- "$candidate/frozen.json" "$candidate/source-sha256.txt"
nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv,noheader
"$TOWER_DINO_RUNTIME_PYTHON" -B "$track/stage_inference.py" "$output/media" "$@"
if [[ "${config[0]}" == dense-* ]]; then
    extractor=extract_dense_head.py
    audit_mode=dino-dense
else
    extractor=extract_dino.py
    audit_mode=dino
fi
"$TOWER_DINO_RUNTIME_PYTHON" -B "$track/$extractor" "$output/media/manifest.json" "$output/embeddings" \
    --model-code "$TOWER_DINO_SOURCE" --weights "$TOWER_DINO_WEIGHTS" --stride "${config[1]}"
"$TOWER_DINO_RUNTIME_PYTHON" -B "$track/audit_packet_inputs.py" "$output/media/manifest.json" "$output/embeddings" \
    --mode "$audit_mode" > "$output/packet-audit.json"
"$TOWER_DINO_FIT_PYTHON" -B "$track/predict_frozen.py" "$candidate" "$output/media/mapping.json" "$output/embeddings" "$output/vision"
(cd "$output" && sha256sum -- packet-audit.json embeddings/summary.json media/mapping.json vision/{predictions.jsonl,loss-only-predictions.jsonl,readout-timings.jsonl,receipt.json} > receipt.sha256)
