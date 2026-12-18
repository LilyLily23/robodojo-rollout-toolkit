#!/usr/bin/env bash
# Validate one established development raw branch then run the already fitted held-layout model.
set -euo pipefail
umask 077
track=$(realpath "$(dirname "$0")")
branch=$(realpath -e "${1:?Pass the sealed T537 shadow branch}")
output=$(realpath -m "${2:?Pass a fresh output folder}")
device=${3:-cpu}
capture="$branch/build_tower/selector2/layout0"
dino=/home/star/.cache/torch/hub
: "${TOWER_DINO_FIT_PYTHON:=/home/star/miniconda3/envs/RoboDojo/bin/python}"
if [[ "$device" == cpu ]]; then
    export CUDA_VISIBLE_DEVICES=
else
    [[ "$device" == cuda && -n "${CUDA_VISIBLE_DEVICES:?An assigned device is required}" && "$CUDA_VISIBLE_DEVICES" != *,* ]]
fi
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
mkdir -- "$output"
"$TOWER_DINO_FIT_PYTHON" -B "$track/check_native_source.py" "$branch" "$capture" "$output/source-audit.json" "$output/action-clock.json" --window 445 520
"$TOWER_DINO_FIT_PYTHON" -B "$track/native_arrival_clock.py" "$capture" "$output/arrival-frontier.json" \
    --window 489 496 --action-clock "$output/action-clock.json"
if [[ "$device" == cuda ]]; then
    strides=(1 2 5 10)
else
    strides=(2 5)
fi
"$TOWER_DINO_FIT_PYTHON" -B "$track/replay_native_head.py" "$track/frozen/dense-dual-v1" "$capture" "$output/readout.json" \
    --id T-537EBB74 --action-clock "$output/action-clock.json" --code "$dino/facebookresearch_dinov2_main" \
    --weights "$dino/checkpoints/dinov2_vitl14_pretrain.pth" --strides "${strides[@]}" --device "$device" \
    --held-layout-readouts "$track/evidence/"{dino-dense-crop-motion,dino-dense-temporal,dino-dense-dual}
(cd "$output" && sha256sum -- source-audit.json action-clock.json arrival-frontier.json readout.json > receipt.sha256)
