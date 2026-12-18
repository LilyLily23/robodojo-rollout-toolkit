#!/usr/bin/env bash
# Run the fixed four-member vision monitor on separate, neutral RGB inputs.
set -euo pipefail
umask 077
track=$(realpath "$(dirname "$0")")
candidate=$(realpath -e "${1:?Pass a frozen four-vote directory}")
output=$(realpath -m "${2:?Pass a new result directory}")
shift 2
: "${CUDA_VISIBLE_DEVICES:?Use exactly one allocated GPU}"
(( $# >= 1 ))
[[ "$CUDA_VISIBLE_DEVICES" != *,* && ! -e "$output" && ! -L "$output" ]]
: "${TOWER_DINO_RUNTIME_PYTHON:=/home/star/miniconda3/envs/wallx/bin/python}"
: "${TOWER_DINO_FIT_PYTHON:=/home/star/miniconda3/envs/RoboDojo/bin/python}"
: "${TOWER_DINO_WEIGHTS:=/home/star/.cache/torch/hub/checkpoints/dinov2_vitl14_pretrain.pth}"
: "${TOWER_DINO_SOURCE:=/home/star/.cache/torch/hub/facebookresearch_dinov2_main}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOWER_RACE3_JOB_ID=${TOWER_RACE3_JOB_ID:-${SLURM_JOB_ID:-$(hostname)-dino-consensus-$$}}
(cd "$track" && sha256sum -c "$candidate/source-sha256.txt")
stride=$(PYTHONPATH="$track" "$TOWER_DINO_RUNTIME_PYTHON" -B - "$candidate/frozen.json" "$TOWER_DINO_WEIGHTS" "$TOWER_DINO_SOURCE" <<'PY'
import json, sys
from pathlib import Path
from stage import sha

config, weights, source = map(Path, sys.argv[1:])
data = json.loads(config.read_text())
if data['schema'] != 'tower_race3_consensus_vision/v1' or data['model_weights_sha256'] != sha(weights):
    raise ValueError('Unexpected sealed model or checkpoint')
for name, fingerprint in data['model_code_sha256'].items():
    if sha(source / name) != fingerprint:
        raise ValueError(f'Changed release dependency {name}')
print(data['encoder_stride_steps'])
PY
)
[[ "$stride" =~ ^[1-9][0-9]*$ ]]
mkdir -- "$output"
printf 'Started %s job_id=%s\n' "$(date -Is)" "$TOWER_RACE3_JOB_ID"
"$TOWER_DINO_RUNTIME_PYTHON" -B "$track/stage_inference.py" "$output/media" "$@"
"$TOWER_DINO_RUNTIME_PYTHON" -B "$track/extract_dense_head.py" "$output/media/manifest.json" "$output/embeddings" \
    --model-code "$TOWER_DINO_SOURCE" --weights "$TOWER_DINO_WEIGHTS" --stride "$stride"
"$TOWER_DINO_RUNTIME_PYTHON" -B "$track/audit_packet_inputs.py" "$output/media/manifest.json" "$output/embeddings" \
    --mode dino-dense > "$output/packet-audit.json"
"$TOWER_DINO_FIT_PYTHON" -B "$track/consensus_candidate.py" predict "$candidate" "$output/media/mapping.json" "$output/embeddings" "$output/vision"
(cd "$output" && sha256sum -- media/mapping.json embeddings/summary.json packet-audit.json vision/* > receipt.sha256)
