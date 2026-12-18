#!/usr/bin/env bash
set -euo pipefail
[[ $# -ge 3 ]]
launcher=$1
state=$2
shift 2
[[ -n ${SLURM_JOB_ID:-} && -n ${CUDA_VISIBLE_DEVICES:-} && $CUDA_VISIBLE_DEVICES != *,* ]]
[[ -x $launcher && $state == /* ]]
export SIM_STATE_ROOT="$state"
exec "$launcher" "$@"
