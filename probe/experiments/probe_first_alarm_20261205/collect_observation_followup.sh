#!/usr/bin/env bash
set -euo pipefail
tasks=(build_tower make_kong pour_liquid_into_cup put_bottles_into_dustbin stack_bowls)
task="${tasks[$SLURM_ARRAY_TASK_ID]}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python=/shared/home/hehexie/Projects/Sim/.venv-sim/bin/python
base=/shared/public/hehexie/Sim/runs/probe-first-alarm-20261204
night=/shared/public/hehexie/Sim/runs/adaptive-detection-20261203-night
root=observation_followup
traces="obs_followup/traces/q25/$task.jsonl.gz"
"$python" score_observation_control.py --probes "$base/probes" --rule-root "$night" \
  --run "$root" --mode q25 --physical-arm adaptive-combined --task "$task" --out "$traces"
"$python" score_selective_queries.py --probes "$base/probes" --run "$root" \
  --scores "$traces" --out "obs_followup/selective/$task.jsonl.gz"
