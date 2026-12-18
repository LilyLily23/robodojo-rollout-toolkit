#!/bin/bash
# Supplemental single-purpose rollout worker (Lead's 17 s2 cells).
# usage: supp_cell_node1.sh <gpu> <server_port>
set -uo pipefail
GPU=${1:?}; PORT=${2:?}; CELLS=${3:-/tmp/supp_s2_cells.txt}
ROOT=/mnt/public/hhx/Sim
B=$ROOT/projects/RoboDojo
# reuse the warmed production HOME of the worker that ran on this GPU
case "$GPU" in
  0) H=/opt/rd_home/w_g0_p7210 ;;
  1) H=/opt/rd_home/w_g1_p7203 ;;
  2) H=/opt/rd_home/w_g2_p7207 ;;
  3) H=/opt/rd_home/w_g3_p7202 ;;
  4) H=/opt/rd_home/w_g4_p7214 ;;
  5) H=/opt/rd_home/w_g5_p7208 ;;
  *) H=/opt/rd_home/supp_g${GPU} ;;
esac
mkdir -p "$H" /opt/rd_home/logs /opt/rd_cell_logs
ulimit -n 1048576 2>/dev/null || true
export HOME=$H
export XDG_CACHE_HOME=$HOME/.cache XDG_CONFIG_HOME=$HOME/.config XDG_DATA_HOME=$HOME/.local/share
export RD_ROOT=$ROOT/projects/RoboDojo
export RD_ROOT_DATA=$ROOT
export RD_DATA_ROOTS=$ROOT
# (no RD_KIT_ARGS GPU pinning in supp mode: CUDA_VISIBLE_DEVICES is enough;
#  combining activeGpu pinning with CUDA_VISIBLE_DEVICES breaks the replicator/renderer here)
export RD_KIT_ARGS=""
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU
export OMP_NUM_THREADS=8 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=$B/sysroot/usr/lib/x86_64-linux-gnu
export RD_OBS_SHRINK=${RD_OBS_SHRINK:-2} RD_PROF=${RD_PROF:-1} RD_BATCH=1
bash "$ROOT/ops_cluster/purge_kit_state.sh" >/dev/null 2>&1 || true
exec /mnt/public/cwy/robodojo-x1pro/env/bin/python "$ROOT/takeover_rollout.py" \
  --task insert_tubes --L 500 --cells-file "$CELLS" --claim \
  --out "$ROOT/takeover" --server "$PORT" --headless --enable_cameras
