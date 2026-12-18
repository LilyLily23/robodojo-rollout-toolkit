#!/bin/bash
# WallX expert policy server (arm4 takeover).  launch_wallx.sh <task> <gpu> <port>
set -uo pipefail
TASK=${1:?task}; GPU=${2:?gpu}; PORT=${3:?port}
R=/mnt/public/hhx/Sim/v2/takeover_4090
LOG=$R/logs/srv_${TASK}_g${GPU}_p${PORT}.log
POL=/mnt/public/hhx/Sim/v2/takeover_restore/wallx_run/XPolicyLab/policy/WallX
CKPT=$R/ckpts/wall-oss-1.0-lite-robodojo/checkpoint
mkdir -p "$(dirname "$LOG")"
if ss -tln 2>/dev/null | grep -q ":$PORT "; then echo "port $PORT taken"; exit 1; fi
cd "$POL" || exit 1
unset CUDA_VISIBLE_DEVICES
export PATH=/mnt/public/hhx/miniconda3/bin:$PATH
export WALLX_CHECKPOINT="$CKPT"
export WALLX_VISION_ATTN_IMPLEMENTATION=${WALLX_VISION_ATTN_IMPLEMENTATION:-sdpa}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export PYTHONUNBUFFERED=1
setsid nohup bash setup_eval_policy_server.sh RoboDojo "$TASK" wall-oss-1.0-lite-robodojo \
    arx_x5 ee 0 "$GPU" wallx "$PORT" 127.0.0.1 >> "$LOG" 2>&1 < /dev/null &
echo "launched pid=$! log=$LOG"
