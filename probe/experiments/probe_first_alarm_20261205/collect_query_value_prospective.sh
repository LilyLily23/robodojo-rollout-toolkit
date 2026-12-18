#!/usr/bin/env bash
set -euo pipefail
tasks=(build_tower make_kong pour_liquid_into_cup put_bottles_into_dustbin stack_bowls)
task="${tasks[$SLURM_ARRAY_TASK_ID]}"
kind="${1:?Supply features or replay}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python=/shared/home/hehexie/Projects/Sim/.venv-sim/bin/python
base=/shared/public/hehexie/Sim/runs/probe-first-alarm-20261204
traces="obs_followup/traces/q25/$task.jsonl.gz"
if [[ "$kind" == features ]]; then
  "$python" prepare_observation_features.py --run observation_followup --trace-file "$traces" \
    --probes "$base/probes" --challengers "$base/challengers" --out "obs_followup/features/q25/$task.npz"
elif [[ "$kind" == replay ]]; then
  "$python" score_query_value_replay.py --probes "$base/probes" --run observation_followup \
    --scores "$traces" --schedule query_value_prospective_schedule.json --out "obs_followup/query_value/$task.jsonl.gz"
else
  exit 2
fi
