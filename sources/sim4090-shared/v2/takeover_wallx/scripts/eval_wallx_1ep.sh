#!/bin/bash
# WallX 1-episode official eval on a cluster node (client) against A100 WallX server.
# Usage: bash eval_wallx_1ep.sh <gpu> [task] [seed] [port]
set -uo pipefail
GPU=${1:-1}; TASK=${2:-fold_clothes}; SEED=${3:-0}; PORT=${4:-6020}
BASE=/mnt/public/cwy/robodojo-x1pro
ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
RUN_ID=wallx_eval_$(date +%Y%m%d_%H%M%S)_g${GPU}
OUT=/mnt/public/hhx/Sim/v2/takeover_wallx/logs
export HOME=/tmp/rd_home_wallx_${RUN_ID}; mkdir -p "$HOME"
export XDG_CACHE_HOME=$HOME/.cache XDG_CONFIG_HOME=$HOME/.config XDG_DATA_HOME=$HOME/.local/share
export RD_KIT_ARGS="--/renderer/activeGpu=${GPU} --/physics/cudaDevice=0 --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/rtx/multiGpu/enabled=false --/app/asyncRendering=false --/app/settings/persistent=false"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=$BASE/sysroot/usr/lib/x86_64-linux-gnu
export OMP_NUM_THREADS=8
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=$ROOT:$ROOT/XPolicyLab
export ROBODOJO_RUN_ID=$RUN_ID
export EVAL_NUM=1
export ROBODOJO_MAX_BASH_RETRIES=2
cd "$ROOT" || exit 1
PY=$BASE/env/bin/python
KIT_ARGS="$RD_KIT_ARGS --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera"
echo "[eval_wallx] task=$TASK seed=$SEED gpu=$GPU port=$PORT run_id=$RUN_ID $(date)"
$PY -u src/eval_client/main.py \
  --task_name "$TASK" --env_cfg_type arx_x5 --num_envs 1 \
  --enable_cameras --kit_args "$KIT_ARGS" \
  --device_id 0 --policy_name WallX --port "$PORT" --protocol ws \
  --policy_server_url "ws://127.0.0.1:${PORT}" \
  --additional_info "ckpt_name=wall-oss-1.0-lite-robodojo,action_type=ee" \
  --seed "$SEED" --host 127.0.0.1 --headless
rc=$?
echo "[eval_wallx] main.py rc=$rc $(date)"
