#!/usr/bin/env bash
#SBATCH --job-name=tower-pi05-compare
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=28G
#SBATCH --time=00:18:00

set -euo pipefail

deployment=${1:?Pass the versioned deployment directory}
max_abs=${2:-0.005}
exec bash "$deployment/capture/serve.sh" compare --max-abs "$max_abs"
