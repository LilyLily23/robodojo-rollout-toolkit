#!/bin/bash
# One-cell takeover smoke for stack_bowls_random via R2SI server (A100:6012 -> node2 tunnel 7218).
set -uo pipefail
B=/mnt/public/cwy/robodojo-x1pro
OUT=/mnt/public/hhx/Sim/smoke_stack_bowls_random
H=/opt/rd_home/w_smoke_bowls
L=/opt/rd_home/logs
mkdir -p "$OUT" "$H" "$L"
export HOME=$H XDG_CACHE_HOME=$H/.cache XDG_CONFIG_HOME=$H/.config XDG_DATA_HOME=$H/.local/share
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=$B/sysroot/usr/lib/x86_64-linux-gnu
export OMP_NUM_THREADS=8 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
export RD_ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
export RD_CLUSTER_HOME=$H
export RD_OBS_SHRINK=2
export RD_EXPERT_OBS_INTERVAL=${RD_EXPERT_OBS_INTERVAL:-1}
export CUDA_VISIBLE_DEVICES=${SMOKE_GPU:-4}
export PYTHONUNBUFFERED=1
cd /mnt/public/hhx/Sim
bash /mnt/public/hhx/Sim/ops_cluster/purge_kit_state.sh
echo "=== SMOKE START $(date +%F_%T) server=${SMOKE_PORT:-7221} gpu=7 task=stack_bowls_random s0 l0 t0 L=800 ==="
"$B/env/bin/python" /mnt/public/hhx/Sim/takeover_rollout.py \
  --task stack_bowls_random --selector 0 --layout 0 --t 0 --L 800 \
  --traj /mnt/public/hhx/Sim/farm/stack_bowls_random/selector0/layout0/traj.npz \
  --server ${SMOKE_PORT:-7221} --out "$OUT" --headless --enable_cameras 2>&1
echo "=== SMOKE EXIT=$? $(date +%F_%T) ==="
