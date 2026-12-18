#!/usr/bin/env bash
set -euo pipefail
tasks=(build_tower make_kong pour_liquid_into_cup put_bottles_into_dustbin stack_bowls)
task="${tasks[$SLURM_ARRAY_TASK_ID]}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python=/shared/home/hehexie/Projects/Sim/.venv-sim/bin/python
base=/shared/public/hehexie/Sim/runs/probe-first-alarm-20261204
"$python" score_query_value_replay.py --probes "$base/probes" --run observation_control \
  --scores "observation_scores/traces/q25/$task.jsonl.gz" --schedule query_value_schedule.json \
  --out "query_value_replay/$task.jsonl.gz"
