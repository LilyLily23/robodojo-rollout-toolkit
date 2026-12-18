#!/usr/bin/env bash
# Run the public V-JEPA 2 checkpoint on the previously approved vision development manifest.
set -euo pipefail
umask 077
track=$(realpath "$(dirname "$0")")
mode=${1:?Pass cpu-smoke, cpu-stratified, or cuda-all}
output=$(realpath -m "${2:?Pass a new result directory}")
: "${TOWER_DINO_RUNTIME_PYTHON:=/home/star/miniconda3/envs/wallx/bin/python}"
: "${TOWER_DINO_FIT_PYTHON:=/home/star/miniconda3/envs/RoboDojo/bin/python}"
: "${TOWER_VIDEO_TRANSFORMERS:=/tmp/tower-vlm-sources-qjy2txob/runtime}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
case "$mode" in
    cpu-smoke)
        export CUDA_VISIBLE_DEVICES=
        args=(--device cpu --max-requests 3 --stride 25 --ids T-537EBB74 T-63AB3B38 T-6183F264 T-13097705)
        ;;
    cpu-stratified)
        export CUDA_VISIBLE_DEVICES=
        args=(--device cpu --stride 50 --ids T-537EBB74 T-63AB3B38 T-6183F264 T-13097705 T-291C92A9 T-E189866C T-853CB431)
        ;;
    cuda-all)
        [[ -n "${CUDA_VISIBLE_DEVICES:?An assigned device is required}" && "$CUDA_VISIBLE_DEVICES" != *,* ]]
        args=(--device cuda --stride 10 --views full-head structure-crop)
        ;;
    *)
        printf 'Unknown development run mode %s\n' "$mode" >&2
        exit 2
        ;;
esac
mkdir -- "$output"
manifest="$track/work/development-media/manifest.json"
checkpoint="$track/work/vjepa2-vitl"
root=$(realpath "$track/../../../..")
base="$root/benchmark/development/race-2"
PYTHONPATH="$TOWER_VIDEO_TRANSFORMERS" "$TOWER_DINO_RUNTIME_PYTHON" -B "$track/vjepa_prefix.py" "$manifest" "$checkpoint" "$output/embeddings" "${args[@]}"
"$TOWER_DINO_RUNTIME_PYTHON" -B "$track/audit_vjepa.py" "$manifest" "$output/embeddings" > "$output/packet-audit.json"
if [[ "$mode" == cuda-all ]]; then
    for view in full-head structure-crop; do
        CUDA_VISIBLE_DEVICES= "$TOWER_DINO_FIT_PYTHON" -B "$track/train_vjepa.py" "$output/embeddings" "$output/packet-audit.json" \
            "$base/development/references.jsonl" "$base/layout_splits.json" "$output/$view" --view "$view"
    done
fi
(cd "$output" && sha256sum -- embeddings/summary.json packet-audit.json > receipt.sha256)
