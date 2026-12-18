#!/bin/bash
# w_tk_local.sh -- local takeover worker wrapper: conda RoboDojo + self-healing loop.
# Usage: w_tk_local.sh <task> <expert_port> <slot> <slot_n>
# NOTE: no `set -u` here -- conda's activate.d scripts reference unbound
# vars (NVCC_PREPEND_FLAGS) and `set -u` would kill the shell (known pitfall).
set -o pipefail
TASK=$1; PORT=$2; SLOT=$3; SLOT_N=$4
export OMNI_KIT_ACCEPT_EULA=YES
export RD_OBS_SHRINK=${RD_OBS_SHRINK:-2}   # validated A/B: cos>0.99999, rel<0.6% (see LATENCY.md)
export PYTHONUNBUFFERED=1
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate RoboDojo
export SLOT SLOT_N
export CONDA_SH="$HOME/miniconda3/etc/profile.d/conda.sh"
export RD_DATA_ROOTS=/media/star/Work/Sim/timing_value_rd
cd /media/star/Work/Sim/timing_value_rd || exit 1
while true; do
  bash run_tcurve.sh "$TASK" "$PORT" /media/star/Work/Sim/timing_value_rd
  echo "=== w_tk_local $TASK slot=$SLOT restart $(date +%H:%M:%S) ==="
  sleep 15
done
