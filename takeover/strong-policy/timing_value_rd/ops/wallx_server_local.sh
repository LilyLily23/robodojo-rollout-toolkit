#!/usr/bin/env bash
# Local (RTX4090) WallX policy server launcher.
# Usage: bash wallx_server_local.sh [task_name] [gpu] [port]
set -euo pipefail
TASK=${1:-fold_clothes_random}
GPU=${2:-0}
PORT=${3:-6020}
export WALLX_REPO=/media/star/Work/Sim/wall-x
export WALLX_CHECKPOINT=/media/star/Work/Sim/ckpts/wall-oss-1.0-lite-robodojo/checkpoint
cd /media/star/Work/Sim/wallx_run/XPolicyLab/policy/WallX
echo "[wallx_server] task=${TASK} gpu=${GPU} port=${PORT} ckpt=${WALLX_CHECKPOINT}"
exec bash setup_eval_policy_server.sh RoboDojo "${TASK}" wall-oss-1.0-lite-robodojo arx_x5 ee 0 "${GPU}" wallx "${PORT}" 0.0.0.0
