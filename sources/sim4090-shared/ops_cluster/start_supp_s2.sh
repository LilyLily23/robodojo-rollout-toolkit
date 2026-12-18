#!/bin/bash
# Supplementary 17 insert_tubes/selector2 cells (09:00-10:15): 4 single-cell-mode procs with claim.
set -uo pipefail
G=/mnt/public/hhx/Sim
L=/opt/rd_home/logs
CF=/tmp/supp_s2_cells.txt
B=/mnt/public/cwy/robodojo-x1pro
LOG=$L/start_supp_s2.log
exec >> "$LOG" 2>&1
echo "=== start_supp_s2 $(date +%F_%T) ==="
# build cells file if absent (from Lead cell list)
if [ ! -s "$CF" ]; then
  : > "$CF"
  for spec in "3 .15" "8 .9" "9 .9" "11 .5" "13 .5" "15 .3" "16 .3" "18 .15" "19 .9" "20 .3" "21 0" "22 0" "23 .3" "24 .9" "25 .15" "26 .15" "27 .9"; do
    set -- $spec; lay=$1; tt=$2
    [ "$tt" = ".15" ] && tt=0.15; [ "$tt" = ".9" ] && tt=0.9; [ "$tt" = ".5" ] && tt=0.5; [ "$tt" = ".3" ] && tt=0.3
    tf=$(ls -d "$G"/farm/insert_tubes/selector2/layout$lay/traj.npz 2>/dev/null | head -1)
    [ -z "$tf" ] && { echo "MISSING traj selector2 layout$lay"; continue; }
    printf "2\t%s\t%s\t%s\n" "$lay" "$tt" "$tf" >> "$CF"
  done
fi
echo "cells file lines=$(wc -l < "$CF")"; cat "$CF"
# extra tunnel for 4th proc (second client on 6022)
for pid in $(pgrep -f "L 7242:localhost:6022" 2>/dev/null); do kill -9 "$pid" 2>/dev/null; done
setsid nohup ssh -N -p 41275 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes -o StrictHostKeyChecking=no -L 7242:localhost:6022 root@113.56.214.18 >> "$L/tunnel_7242.log" 2>&1 < /dev/null &
sleep 2
echo "7242=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:7242/)"
export HOME=/opt/rd_home/w_supp_s2 XDG_CACHE_HOME=/opt/rd_home/w_supp_s2/.cache XDG_CONFIG_HOME=/opt/rd_home/w_supp_s2/.config XDG_DATA_HOME=/opt/rd_home/w_supp_s2/.local/share
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=$B/sysroot/usr/lib/x86_64-linux-gnu
export OMP_NUM_THREADS=8 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
export RD_ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
export RD_CLUSTER_HOME=/opt/rd_home/w_supp_s2
export RD_OBS_SHRINK=2
export RD_EXPERT_OBS_INTERVAL=1
mkdir -p /opt/rd_home/w_supp_s2
cd "$G"
bash /mnt/public/hhx/Sim/ops_cluster/purge_kit_state.sh
launch(){ local gpu=$1 port=$2 name=$3
  setsid nohup env CUDA_VISIBLE_DEVICES=$gpu timeout 7200 "$B/env/bin/python" takeover_rollout.py \
    --task insert_tubes --L 500 --cells-file "$CF" --claim --out "$G/takeover" \
    --server "$port" --headless --enable_cameras > "$L/supp_s2_$name.log" 2>&1 < /dev/null &
  echo "launched $name gpu=$gpu server=$port"
}
launch 3 7231 w1
launch 4 7233 w2
launch 5 7236 w3
launch 6 7242 w4
sleep 20
echo "=== procs ==="; ps -eo pid,etime,args | grep "[t]akeover_rollout.py" | cut -c1-120
echo "=== done $(date +%H:%M:%S) ==="
