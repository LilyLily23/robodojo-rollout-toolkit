#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
state=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/rd-narrow-confirmation.${SLURM_JOB_ID}.XXXXXXXX")
trap 'rm -rf -- "$state" || true' EXIT
export RD_PROBE_SIM_STATE="$state"
export RD_PLAN="$here/prospective_narrow_plan.json"
bash "$here/observation-runner/run_case.sh" full_development "${SLURM_ARRAY_TASK_ID}" 0 "$here/observation_followup" \
  --modes adaptive-combined --pi05-memory-fraction .30 --cell-timeout 1200
