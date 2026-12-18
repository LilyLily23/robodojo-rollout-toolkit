#!/bin/bash
# WallX batch eval on cluster node: one task + one selector, EVAL_NUM episodes,
# media (eval_result videos) on node-local disk via cwd; small meta copied to yrfs.
# Usage: bash eval_wallx_batch.sh <gpu> <task> <selector> <eval_num> <port> <tag>
set -uo pipefail
GPU=${1:?}; TASK=${2:?}; SEL=${3:?}; EVAL_NUM_ARG=${4:?}; PORT=${5:-6020}; TAG=${6:-prod}
BASE=/mnt/public/cwy/robodojo-x1pro
ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
META=/mnt/public/hhx/Sim/v2/takeover_wallx
WORK=/opt/rd_media_wallx/prod/${TASK}_sel${SEL}_${TAG}
mkdir -p "$WORK" "$META/logs" "$META/$TASK"
RUN_ID=wallx_${TASK}_sel${SEL}_${TAG}_$(date +%Y%m%d_%H%M%S)
export HOME=/tmp/rd_home_${RUN_ID}; mkdir -p "$HOME"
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
export EVAL_NUM=$EVAL_NUM_ARG
export ROBODOJO_MAX_BASH_RETRIES=2
KIT_ARGS="$RD_KIT_ARGS --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera"
cd "$WORK" || exit 1
echo "[batch_wallx] task=$TASK sel=$SEL eval_num=$EVAL_NUM_ARG gpu=$GPU port=$PORT run=$RUN_ID cwd=$WORK $(date)"
"$BASE/env/bin/python" -u "$ROOT/src/eval_client/main.py" \
  --task_name "$TASK" --env_cfg_type arx_x5 --num_envs 1 \
  --enable_cameras --kit_args "$KIT_ARGS" \
  --device_id 0 --policy_name WallX --port "$PORT" --protocol ws \
  --policy_server_url "ws://127.0.0.1:${PORT}" \
  --additional_info "ckpt_name=wall-oss-1.0-lite-robodojo,action_type=ee" \
  --seed "$SEL" --host 127.0.0.1 --headless
rc=$?
echo "[batch_wallx] main.py rc=$rc $(date)"
# copy small meta (result json + resume manifest) to yrfs for this run
SRC="$WORK/eval_result/RoboDojo/$TASK/WallX/arx_x5/${SEL}_ckpt_name=wall-oss-1.0-lite-robodojo,action_type=ee"
if [ -d "$SRC" ]; then cp -f "$SRC"/*.json "$META/$TASK/" 2>/dev/null; fi
echo "[batch_wallx] meta synced -> $META/$TASK $(date)"
