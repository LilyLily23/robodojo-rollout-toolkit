#!/usr/bin/env bash
set -euo pipefail
tasks=(build_tower make_kong pour_liquid_into_cup put_bottles_into_dustbin stack_bowls)
task="${tasks[$SLURM_ARRAY_TASK_ID]}"
shared=/shared/public/hehexie/Sim/runs/probe-first-alarm-20261204
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for mode in q25 q50; do
  filed="physical_scores/$mode/$task.jsonl.gz"
  if [[ -f "$filed" ]]; then
    /shared/home/hehexie/Projects/Sim/.venv-sim/bin/python prepare_physical_features.py \
      --run "$mode" --trace-file "$filed" --probes "$shared/probes" --challengers "$shared/challengers" \
      --out "physical_features/$mode/$task.npz"
  fi
done
