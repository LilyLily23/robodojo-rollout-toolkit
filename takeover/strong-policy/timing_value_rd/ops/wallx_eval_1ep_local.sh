#!/usr/bin/env bash
# Local (RTX4090) official RoboDojo eval client -- 1 episode against an already
# running WallX policy server (localhost).
# Usage: bash wallx_eval_1ep_local.sh [task] [seed] [port] [num_envs]
set -euo pipefail
TASK=${1:-fold_clothes_random}
SEED=${2:-0}
PORT=${3:-6020}
NUM_ENVS=${4:-1}
ROOT=/media/star/Work/Sim/projects/RoboDojo
cd "${ROOT}"
export PYTHONPATH="${ROOT}:${ROOT}/XPolicyLab:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=0
export ROBODOJO_RUN_ID="wallx_local_$(date +%Y%m%d_%H%M%S)"
export EVAL_NUM=1
export ROBODOJO_MAX_BASH_RETRIES=2
source /home/star/miniconda3/etc/profile.d/conda.sh
conda activate RoboDojo
KIT_ARGS="--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera"
echo "[wallx_eval] task=${TASK} seed=${SEED} port=${PORT} num_envs=${NUM_ENVS} run_id=${ROBODOJO_RUN_ID}"
set +e
python -u src/eval_client/main.py \
  --task_name "${TASK}" \
  --env_cfg_type arx_x5 \
  --num_envs "${NUM_ENVS}" \
  --enable_cameras \
  --kit_args "${KIT_ARGS}" \
  --device_id 0 \
  --policy_name WallX \
  --port "${PORT}" \
  --protocol ws \
  --policy_server_url "ws://127.0.0.1:${PORT}" \
  --additional_info "ckpt_name=wall-oss-1.0-lite-robodojo,action_type=ee" \
  --seed "${SEED}" \
  --host 127.0.0.1 \
  --headless
rc=$?
set -e
echo "[wallx_eval] main.py exited rc=${rc}"
exit "${rc}"
