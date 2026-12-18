#!/bin/bash
# Run one takeover cell under the ptrace crash catcher (native stack on SIGSEGV).
# Usage: catch_cell_node1.sh <gpu> <outroot> <tag> -- <takeover_rollout args...>
GPU=$1; OUTROOT=$2; TAG=$3; shift 3
[ "${1:-}" = "--" ] && shift
source /mnt/public/hhx/Sim/ops_cluster/env_node1.sh
export CUDA_VISIBLE_DEVICES=$GPU
mkdir -p "$OUTROOT/logs"
CATCHLOG="$OUTROOT/logs/ptrace_catch_${TAG}.log"
APPSTDOUT="$OUTROOT/logs/app_stdout_${TAG}.log"
rm -f "$CATCHLOG" "$APPSTDOUT"
cd /mnt/public/hhx/Sim || exit 1
/opt/rd_home/tools/ptrace_catcher "$CATCHLOG" "$PYTHON" /mnt/public/hhx/Sim/takeover_rollout.py "$@" > "$APPSTDOUT" 2>&1
echo "EXIT=$? CATCHLOG=$CATCHLOG APPSTDOUT=$APPSTDOUT"
