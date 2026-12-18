#!/usr/bin/env bash
#SBATCH --job-name=rd-pi05-probe2
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=28G
#SBATCH --time=04:00:00

set -euo pipefail
umask 077
launcher=${1:?Supply the absolute deployed launcher directory}
shift
[[ $launcher = /* && -r $launcher/probe_rollout.py ]]
[[ -n ${SLURM_ARRAY_TASK_ID:-} && -n ${CUDA_VISIBLE_DEVICES:-} && $CUDA_VISIBLE_DEVICES != *,* ]]
[[ ${SLURM_JOB_GRES:-} != *gpu:* ]]
exec python3 -Bu "$launcher/probe_rollout.py" run "$@"
