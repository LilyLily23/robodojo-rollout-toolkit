#!/usr/bin/env bash
#SBATCH --job-name=rd-vpp2-e50-audit
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=03:00:00

set -euo pipefail
umask 077
project=${SIM_PROJECT_ROOT:-$HOME/Projects/Sim}
run=$(realpath -- "${1:?Supply the campaign root}")
shift
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
exec srun --ntasks=1 "$project/.venv-sim/bin/python" -B "$project/runtime/vpp2-e50-kong-20261126/audit_vpp2.py" "$run" "$@"
