#!/usr/bin/env bash
#SBATCH --job-name=rd-dense-r3r4
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=28G
#SBATCH --gres=shard:16
#SBATCH --time=00:25:00

set -euo pipefail
umask 077
ulimit -c 0

fail() { printf 'dense.sbatch: %s\n' "$*" >&2; exit 2; }

(( $# >= 3 )) || fail 'usage: dense.sbatch /absolute/runtime output-root shard-count [worker options...]'
runtime=$1
output_root=$2
shards=$3
shift 3
[[ $runtime = /* && -r $runtime/worker.py && -s $runtime/replay_plan.jsonl ]] ||
    fail 'runtime must be absolute and contain readable worker.py and nonempty replay_plan.jsonl'
[[ -n $output_root ]] || fail 'output-root cannot be empty'
shard=${SLURM_ARRAY_TASK_ID:-}
[[ $shards =~ ^[1-9][0-9]{0,8}$ && $shard =~ ^(0|[1-9][0-9]{0,8})$ ]] && (( shard < shards )) ||
    fail 'submit a Slurm array whose task IDs are in [0, shard-count)'

# A scheduler GPU shard is a reservation, not a hard limit on physical VRAM.
gpu_shards=${SLURM_SHARDS_ON_NODE:-}
[[ $gpu_shards =~ ^[0-9]{1,3}$ ]] && (( 10#$gpu_shards >= 16 )) ||
    fail "expected a Slurm allocation of at least 16 GPU shards; got ${gpu_shards:-unset}"
[[ ${CUDA_VISIBLE_DEVICES:-} =~ ^([0-9]+|GPU-[[:xdigit:]-]+)$ ]] ||
    fail 'expected exactly one CUDA device assigned by Slurm'

root="$HOME/Projects/Sim"
repo="$root/projects/RoboDojo"
policy="$repo/XPolicyLab/policy/Pi_05"
python="$root/.venv-pi05/bin/python"
data=/shared/public/hehexie/Sim
raw="$data/delivery_20261201/raw"
checkpoint="$data/pi05_ckpt/RoboDojo-sim-arx_x5-joint-0/59999"
legacy="$data/runs/pi05-probe-20261201/tools/capture-v6"
[[ -x $python ]] || fail "historical Python is not executable: $python"
for path in "$policy/openpi/src" "$raw" "$checkpoint" "$legacy" "$data/pi05_cache"; do
    [[ -d $path ]] || fail "required directory is missing: $path"
done

export PYTHONPATH="$repo:$repo/XPolicyLab:$policy/openpi/src:$policy/openpi/packages/openpi-client/src:$runtime"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENPI_DATA_HOME="$data/pi05_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.40
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

printf 'dense replay: node=%s shard=%s/%s CUDA_VISIBLE_DEVICES=%s gpu_shards=%s\n' \
    "${SLURMD_NODENAME:-unknown}" "$shard" "$shards" "$CUDA_VISIBLE_DEVICES" "$gpu_shards" >&2
exec "$python" -Bu "$runtime/worker.py" \
    --raw-root "$raw" --plan "$runtime/replay_plan.jsonl" --output-root "$output_root" \
    --repo "$repo" --checkpoint "$checkpoint" --legacy "$legacy" \
    --shard "$shard" --shards "$shards" "$@"
