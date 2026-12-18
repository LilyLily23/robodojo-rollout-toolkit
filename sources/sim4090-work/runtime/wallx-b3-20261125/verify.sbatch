#!/usr/bin/env bash
#SBATCH --job-name=rd-wallx-b3-audit
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=03:00:00

set -euo pipefail
umask 077
project=${SIM_PROJECT_ROOT:-$HOME/Projects/Sim}
run=$(realpath -- "${1:?Supply the campaign root}")
shift
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
exec srun --ntasks=1 "$project/.venv-sim/bin/python" -B "$project/runtime/wallx-b3-20261125/audit_results.py" "$run" "$@"
