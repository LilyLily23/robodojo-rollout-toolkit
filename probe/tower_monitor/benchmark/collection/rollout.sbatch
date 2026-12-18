#!/usr/bin/env bash
#SBATCH --job-name=tower-pi05
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=28G
#SBATCH --time=01:15:00

set -euo pipefail

deployment=${1:?Pass the versioned deployment directory}
campaign=${2:?Pass the campaign output directory}
plan=${3:?Pass the rollout plan TSV}
cells_per_job=${4:?Pass the number of layouts per array task}
sim_project=${TOWER_SIM_PROJECT:-/shared/home/hehexie/Projects/Sim}

exec "$sim_project/.venv-sim/bin/python" "$deployment/worker.py" \
    --campaign "$campaign" --plan "$plan" --cells-per-job "$cells_per_job"
