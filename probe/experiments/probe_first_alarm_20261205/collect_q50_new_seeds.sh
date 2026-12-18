#!/usr/bin/env bash
set -euo pipefail
tasks=(build_tower make_kong pour_liquid_into_cup put_bottles_into_dustbin stack_bowls)
task="${tasks[$SLURM_ARRAY_TASK_ID]}"
mode="${1:-q50}"
[[ "$mode" == q25 || "$mode" == q50 ]]
base=/shared/public/hehexie/Sim/runs/probe-first-alarm-20261204
night=/shared/public/hehexie/Sim/runs/adaptive-detection-20261203-night
python=/shared/home/hehexie/Projects/Sim/.venv-sim/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
traces="new_seed/traces/$mode/$task.jsonl.gz"
"$python" score_q25_development.py --probes "$base/probes" --rule-root "$night" \
  --run "${mode}_new_seed" --mode "$mode" --task "$task" --out "$traces"
"$python" prepare_physical_features.py --run "${mode}_new_seed" --trace-file "$traces" \
  --probes "$base/probes" --challengers "$base/challengers" --out "new_seed/features/$mode/$task.npz"
