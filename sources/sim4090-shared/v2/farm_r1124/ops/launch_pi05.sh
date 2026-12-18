#!/bin/bash
# pi0.5 (Pi_05) policy server for the r1124 farm.  ss -tln is the ONLY readiness check.
set -uo pipefail
GPU=${1:?gpu}; PORT=${2:?port}; TASK=${3:-pour_liquid_into_cup}
LOG=${4:-/mnt/public/hhx/Sim/v2/farm_r1124/logs/pi05_g${GPU}_p${PORT}.log}
VENV=/mnt/public/hhx/Sim/pi05_env
REPO=/mnt/public/hhx/Sim/projects/RoboDojo
POLICY="$REPO/XPolicyLab/policy/Pi_05"
CKPT=/mnt/public/hhx/Sim/pi05_ckpt/RoboDojo-sim-arx_x5-joint-0/59999
mkdir -p "$(dirname "$LOG")"
if ss -tln 2>/dev/null | grep -q ":$PORT "; then echo "port $PORT taken"; exit 1; fi
[ -x "$VENV/bin/python" ] || { echo "missing venv"; exit 1; }
[ -d "$CKPT/params" ] || { echo "missing ckpt $CKPT"; exit 1; }
export PYTHONPATH="$REPO:$POLICY/openpi/src:$POLICY/openpi/packages/openpi-client/src"
export OPENPI_DATA_HOME=/mnt/public/hhx/Sim/pi05_cache
export CUDA_VISIBLE_DEVICES="$GPU"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_MEM_FRACTION:-0.40}"
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore::UserWarning
cd "$POLICY" || exit 1
setsid nohup "$VENV/bin/python" "$REPO/XPolicyLab/setup_policy_server.py" \
  --config_path "$POLICY/deploy.yml" --overrides \
    port="$PORT" host=127.0.0.1 bench_name=RoboDojo task_name="$TASK" \
    ckpt_name=RoboDojo-sim-arx_x5-joint-0 env_cfg_type=arx_x5 seed=0 \
    policy_name=Pi_05 action_type=joint action_dim=14 checkpoint_path="$CKPT" \
  > "$LOG" 2>&1 < /dev/null &
echo "launched pid=$! log=$LOG"
