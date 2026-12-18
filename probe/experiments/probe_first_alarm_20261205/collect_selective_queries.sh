#!/usr/bin/env bash
set -euo pipefail
tasks=(build_tower make_kong pour_liquid_into_cup put_bottles_into_dustbin stack_bowls)
task="${tasks[$SLURM_ARRAY_TASK_ID]}"
kind="${1:?Supply development or observation}"
if [[ "$kind" == development ]]; then
  run=q25
  source_root=physical_scores/q25
elif [[ "$kind" == observation ]]; then
  run=observation_control
  source_root=observation_scores/traces/q25
else
  exit 2
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python=/shared/home/hehexie/Projects/Sim/.venv-sim/bin/python
base=/shared/public/hehexie/Sim/runs/probe-first-alarm-20261204
"$python" score_selective_queries.py --probes "$base/probes" --run "$run" \
  --scores "$source_root/$task.jsonl.gz" --out "selective_replay/$kind/$task.jsonl.gz"
