#!/usr/bin/env bash
#SBATCH --job-name=rd-vpp2-e50
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00

set -euo pipefail
umask 077
project=${SIM_PROJECT_ROOT:-$HOME/Projects/Sim}
runtime="$project/runtime/vpp2-e50-kong-20261126"
run=${1:?Supply the VPP2 run directory}
plan=${2:?Supply the shard index}
base_port=${3:?Supply the first loopback port}
port_span=${4:-46}
[[ $base_port =~ ^[0-9]+$ && $port_span =~ ^[0-9]+$ && ${SLURM_ARRAY_TASK_ID:-} =~ ^[0-9]+$ ]]
((port_span > 0 && base_port >= 20754 && base_port + port_span <= 20800))
port=$((base_port + SLURM_ARRAY_TASK_ID % port_span))
exec srun --ntasks=1 bash "$runtime/run_vpp2_shard.sh" "$run" "$plan" "$port"
