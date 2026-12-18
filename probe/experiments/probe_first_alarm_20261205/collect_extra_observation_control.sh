#!/usr/bin/env bash
set -euo pipefail
tasks=(build_tower make_kong pour_liquid_into_cup put_bottles_into_dustbin stack_bowls)
task="${tasks[$SLURM_ARRAY_TASK_ID]}"
base=/shared/public/hehexie/Sim/runs/probe-first-alarm-20261204
night=/shared/public/hehexie/Sim/runs/adaptive-detection-20261203-night
python=/shared/home/hehexie/Projects/Sim/.venv-sim/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
traces="observation_scores/traces/q25/$task.jsonl.gz"
"$python" score_observation_control.py --probes "$base/probes" --rule-root "$night" \
  --run observation_control --mode q25 --physical-arm adaptive-combined --task "$task" --out "$traces"
"$python" prepare_observation_features.py --run observation_control --trace-file "$traces" \
  --probes "$base/probes" --challengers "$base/challengers" --out "observation_scores/features/q25/$task.npz"
