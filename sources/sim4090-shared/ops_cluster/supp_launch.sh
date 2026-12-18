#!/bin/bash
# Clean-env supplemental launcher (mirrors the known-good testB env exactly).
# usage: supp_launch.sh <gpu> <port> <cells_file>
set -uo pipefail
GPU=${1:?}; PORT=${2:?}; CELLS=${3:?}
ROOT=/mnt/public/hhx/Sim
B=/mnt/public/cwy/robodojo-x1pro
case "$GPU" in
  0) H=/opt/rd_home/w_g0_p7210 ;; 1) H=/opt/rd_home/w_g1_p7203 ;;
  2) H=/opt/rd_home/w_g2_p7207 ;; 3) H=/opt/rd_home/w_g3_p7202 ;;
  4) H=/opt/rd_home/w_g4_p7214 ;; 5) H=/opt/rd_home/w_g5_p7208 ;;
  *) H=/opt/rd_home/supp_g${GPU} ;;
esac
exec env -i \
  PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  HOME="$H" \
  RD_ROOT="$ROOT/projects/RoboDojo" RD_ROOT_DATA="$ROOT" RD_DATA_ROOTS="$ROOT" \
  CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=8 \
  OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES \
  PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID \
  VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json \
  LD_LIBRARY_PATH="$B/sysroot/usr/lib/x86_64-linux-gnu" \
  RD_OBS_SHRINK=2 RD_PROF=1 RD_BATCH=1 \
  "$B/env/bin/python" "$ROOT/takeover_rollout.py" \
  --task insert_tubes --L 500 --cells-file "$CELLS" --claim \
  --out "$ROOT/takeover" --server "$PORT" --headless --enable_cameras
