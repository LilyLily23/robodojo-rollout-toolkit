#!/usr/bin/env bash
#SBATCH --job-name=rd-1126-shard-proof
#SBATCH --exclude=node5
#SBATCH --time=00:27:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=10
#SBATCH --gres=shard:6
#SBATCH --array=0
set -euo pipefail
umask 077
project=$HOME/Projects/Sim
runs=/shared/public/hehexie/Sim/runs
vla="$runs/repair-1126"
cap="$runs/cap-replay-1126"
q="$vla/shard-proof"
report="$q/$SLURM_ARRAY_JOB_ID"
mkdir -p -- "$report"
uuid=$(PYTHONPATH= "$project/.venv-sim/bin/python" -B "$project/runtime/sim/cuda_uuid.py")
[[ $uuid =~ ^GPU-[a-fA-F0-9-]+$ && $CUDA_VISIBLE_DEVICES != *,* ]]
printf 'Host=%s GPU=%s CUDA=%s\n' "$(hostname -s)" "$uuid" "$CUDA_VISIBLE_DEVICES" | tee "$report/assignment.txt"
{
    printf 'Timestamp, allocated GPU, total VRAM MiB, used VRAM MiB, utilization\n'
    nvidia-smi -i "$uuid" --query-gpu=timestamp,uuid,memory.total,memory.used,utilization.gpu --format=csv,noheader,nounits --loop-ms=1500
} >"$report/board-memory.csv" &
board=$!
{
    printf 'Timestamp, GPU, process ID, used VRAM MiB\n'
    nvidia-smi -i "$uuid" --query-compute-apps=timestamp,gpu_uuid,pid,used_gpu_memory --format=csv,noheader,nounits --loop-ms=1500
} >"$report/process-memory.csv" &
processes=$!
cleanup() { kill "$board" "$processes" 2>/dev/null || true; }
trap cleanup EXIT

srun --exact --exclusive --ntasks=1 --cpus-per-task=5 --mem=16G --gres=shard:3 \
    bash "$project/runtime/repair-1126-v6/replay_worker.sbatch" "$project/runtime/repair-1126-v6" \
    "$vla" "$q/vla" dlaa_after_restore_motion >"$report/vla.log" 2>&1 &
vla_step=$!
CAP_RESULT_SET=production-results srun --exact --exclusive --ntasks=1 --cpus-per-task=5 --mem=16G --gres=shard:3 \
    bash "$cap/cap_production.sbatch" "$project/runtime/cap-replay-1126-v2" "$cap/shard-proof" >"$report/cap.log" 2>&1 &
cap_step=$!
vla_status=0
cap_status=0
wait "$vla_step" || vla_status=$?
wait "$cap_step" || cap_status=$?
printf '{"vla":%d,"cap":%d}\n' "$vla_status" "$cap_status" | tee "$report/step-results.json"
exit "$(( vla_status > 0 || cap_status > 0 ))"
