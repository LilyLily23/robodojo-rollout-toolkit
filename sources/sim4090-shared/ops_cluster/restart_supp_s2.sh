#!/bin/bash
# Restart supp squad: 3 procs, separate HOMEs, staggered, OMP=4 (avoid curobo prewarm contention).
set -uo pipefail
G=/mnt/public/hhx/Sim
L=/opt/rd_home/logs
CF=/tmp/supp_s2_cells.txt
B=/mnt/public/cwy/robodojo-x1pro
LOG=$L/restart_supp_s2.log
exec >> "$LOG" 2>&1
echo "=== restart_supp_s2 $(date +%F_%T) ==="
for pid in $(pgrep -f "takeover_rollout.py --task insert_tubes --L 500" 2>/dev/null); do echo "kill old supp pid=$pid"; kill -9 "$pid" 2>/dev/null; done
for pid in $(pgrep -f "timeout 7200" 2>/dev/null); do kill -9 "$pid" 2>/dev/null; done
sleep 3
echo "old procs left=$(ps -eo args | grep -c '[t]akeover_rollout.py --task insert_tubes --L 500')"
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=$B/sysroot/usr/lib/x86_64-linux-gnu
export OMP_NUM_THREADS=4 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export RD_ROOT=$G/projects/RoboDojo
export PYTHONPATH=$RD_ROOT:$RD_ROOT/XPolicyLab
export RD_OBS_SHRINK=2
export RD_EXPERT_OBS_INTERVAL=1
export PYTHONUNBUFFERED=1
cd "$G"
bash /mnt/public/hhx/Sim/ops_cluster/purge_kit_state.sh
launch(){ local gpu=$1 port=$2 n=$3
  local H=/opt/rd_home/w_supp_$n
  mkdir -p "$H"
  setsid nohup env HOME=$H XDG_CACHE_HOME=$H/.cache XDG_CONFIG_HOME=$H/.config XDG_DATA_HOME=$H/.local/share \
    RD_CLUSTER_HOME=$H CUDA_VISIBLE_DEVICES=$gpu timeout 5400 "$B/env/bin/python" takeover_rollout.py \
    --task insert_tubes --L 500 --cells-file "$CF" --claim --out "$G/takeover" \
    --server "$port" --headless --enable_cameras > "$L/supp2_$n.log" 2>&1 < /dev/null &
  echo "launched $n gpu=$gpu port=$port HOME=$H"
}
launch 3 7231 w1
sleep 45
launch 4 7233 w2
sleep 45
launch 5 7236 w3
sleep 15
echo "=== procs ==="; ps -eo pid,etime,args | grep "[t]akeover_rollout.py --task insert_tubes --L 500" | cut -c1-110
echo "=== done $(date +%H:%M:%S) ==="
