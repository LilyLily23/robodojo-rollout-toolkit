#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
runner=/shared/public/hehexie/Sim/runs/adaptive-detection-20261203-night/runner/run_case.sh
mode="${1:-q50}"
[[ "$mode" == q25 || "$mode" == q50 ]]
state=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/rd-probe-new-seed.${SLURM_JOB_ID}.XXXXXXXX")
trap 'rm -rf -- "$state" || true' EXIT
export RD_PROBE_SIM_STATE="$state"
export RD_PLAN="$here/q50_new_seed_plan.json"
bash "$runner" full_development "${SLURM_ARRAY_TASK_ID}" 0 "$here/${mode}_new_seed" --modes "$mode" --pi05-memory-fraction .30 --cell-timeout 1650
