#!/usr/bin/env bash
set -euo pipefail
tasks=(build_tower make_kong pour_liquid_into_cup put_bottles_into_dustbin stack_bowls)
task="${tasks[$SLURM_ARRAY_TASK_ID % 5]}"
if (( SLURM_ARRAY_TASK_ID < 5 )); then
  stage=first
  run=observation_control
  trace=observation_scores/traces/q25
else
  stage=prospective
  run=observation_followup
  trace=obs_followup/traces/q25
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python=/shared/home/hehexie/Projects/Sim/.venv-sim/bin/python
base=/shared/public/hehexie/Sim/runs/probe-first-alarm-20261204
"$python" score_single_midpoint_teacher.py --probes "$base/probes" --run "$run" \
  --scores "$trace/$task.jsonl.gz" --out "midpoint_teacher/$stage/$task.jsonl.gz"
