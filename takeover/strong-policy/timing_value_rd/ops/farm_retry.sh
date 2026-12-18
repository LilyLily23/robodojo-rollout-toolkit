#!/bin/bash
# Usage: farm_retry.sh <task> <selector> <layouts> <log> <port>
export OMNI_KIT_ACCEPT_EULA=YES
export RD_OBS_SHRINK=${RD_OBS_SHRINK:-2}   # validated 2x transport shrink (4x fewer bytes)
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate RoboDojo
cd /media/star/Work/Sim/timing_value_rd
for i in $(seq 1 30); do
  python farm_rollout.py --task "$1" --selector "$2" --layouts "$3" --server "$5" \
    --out /media/star/Work/Sim/timing_value_rd/farm --headless --enable_cameras >> "$4" 2>&1
  echo "=== farm_retry pass $i exit code $? $(date +%H:%M:%S) ===" >> "$4"
  sleep 10
done
