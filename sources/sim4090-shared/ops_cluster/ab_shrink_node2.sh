#!/bin/bash
# A/B: single-cell stack_bowls_random s0/l0/t0 with RD_OBS_SHRINK=2 then =1 on GPU3 via 7226.
# Pauses w4 (GPU3) during A/B, restarts it at the end.
set -uo pipefail
B=/mnt/public/cwy/robodojo-x1pro
OPS=/mnt/public/hhx/Sim/ops_cluster
L=/opt/rd_home/logs
H=/opt/rd_home/w_ab_bowls
mkdir -p "$H" "$L" /mnt/public/hhx/Sim/ab_shrink2 /mnt/public/hhx/Sim/ab_shrink1
echo "=== A/B start $(date +%F_%T) ==="
# stop w4 (GPU3/7226)
kill_subtree(){ local r=$1 c; for c in $(ps -eo pid,ppid | awk -v r="$r" '$2==r{print $1}'); do kill_subtree "$c"; done; kill -TERM "$r" 2>/dev/null; }
for pid in $(ps -eo pid,args | grep -F "cluster_worker.sh" | grep -F "stack_bowls_random 7226" | grep -v grep | awk '{print $1}'); do echo "stop w4 $pid"; kill_subtree "$pid"; done
sleep 4
for pid in $(ps -eo pid,args | grep -E "run_tcurve|takeover_rollout" | grep -v grep | awk '{print $1}'); do kill -9 "$pid" 2>/dev/null; done
sleep 3
echo "w4 stopped; free GPU3"
run_one(){ # shrink outdir
  local shrink=$1 out=$2
  echo "=== AB shrink=$shrink $(date +%H:%M:%S) ==="
  export HOME=$H XDG_CACHE_HOME=$H/.cache XDG_CONFIG_HOME=$H/.config XDG_DATA_HOME=$H/.local/share
  export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
  export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
  export LD_LIBRARY_PATH=$B/sysroot/usr/lib/x86_64-linux-gnu
  export OMP_NUM_THREADS=8 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
  export RD_ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
  export RD_CLUSTER_HOME=$H
  export RD_OBS_SHRINK=$shrink
  export RD_EXPERT_OBS_INTERVAL=1
  export CUDA_VISIBLE_DEVICES=3
  export PYTHONUNBUFFERED=1
  cd /mnt/public/hhx/Sim
  bash "$OPS/purge_kit_state.sh"
  "$B/env/bin/python" /mnt/public/hhx/Sim/takeover_rollout.py \
    --task stack_bowls_random --selector 0 --layout 0 --t 0 --L 800 \
    --traj /mnt/public/hhx/Sim/farm/stack_bowls_random/selector0/layout0/traj.npz \
    --server 7226 --out "$out" --headless --enable_cameras 2>&1 | tee -a "$L/ab_shrink${shrink}.log" | grep -aE "\[tko\]|Traceback|error" | tail -5
  echo "=== AB shrink=$shrink exit=$? $(date +%H:%M:%S) ==="
}
run_one 2 /mnt/public/hhx/Sim/ab_shrink2
run_one 1 /mnt/public/hhx/Sim/ab_shrink1
echo "=== A/B done $(date +%F_%T) -> restart w4 ==="
setsid nohup env RD_BATCH=4 RD_OBS_SHRINK=2 bash "$OPS/w_bowls_node2.sh" 3 7226 "0,1,2,3,4,5,6,7" 8 > "$L/w_bowls_w4_g3_7226.log" 2>&1 < /dev/null &
sleep 3
echo "=== A/B ALL DONE $(date +%H:%M:%S) ==="
