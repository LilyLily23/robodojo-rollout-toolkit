#!/bin/bash
# test_cell.sh -- run one takeover cell with full logging.
cd /media/star/Work/Sim/timing_value_rd || exit 1
export OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate RoboDojo
exec python takeover_rollout.py \
  --task stack_blocks --selector 0 --layout 1 \
  --traj /media/star/Work/Sim/timing_value_rd/farm/stack_blocks/selector0/layout1/traj.npz \
  --t 0.3 --L 550 --server 7101 --out /tmp/tk_x \
  --headless --enable_cameras
