#!/usr/bin/env bash
#SBATCH --job-name=rd-wallx-b3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=05:00:00

set -euo pipefail
umask 077
project=${SIM_PROJECT_ROOT:-$HOME/Projects/Sim}
runtime="$project/runtime/wallx-b3-20261125"
exec srun --ntasks=1 bash "$runtime/run-shard-prod.sh" "$@"
