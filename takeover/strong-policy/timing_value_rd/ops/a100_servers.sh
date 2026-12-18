#!/bin/bash
# Relaunch all TimingValue policy servers on A100.
# VPP2: one instance per task per GPU (sb on 6021/6023/6025, it on 6022/6024/6026)
source /mnt/public/hhx/miniconda3/etc/profile.d/conda.sh
V=/mnt/public/hhx/projects/RoboDojo/XPolicyLab/policy/VPP2
LOG=/mnt/public/hhx/timing_value_rd/logs

start_vpp2 () {  # port gpu task
  local P=$1 G=$2 T=$3
  conda activate vpp2
  cd "$V" || return
  setsid nohup bash -c "cd $V && source /mnt/public/hhx/miniconda3/etc/profile.d/conda.sh && conda activate vpp2 && bash setup_eval_policy_server.sh RoboDojo $T joint2b_s100000 arx_x5 ee 0 $G vpp2 $P 127.0.0.1" > "$LOG/vpp2_$P.log" 2>&1 < /dev/null &
  sleep 2
}

start_vpp2 6021 0 stack_blocks
start_vpp2 6022 1 insert_tubes
start_vpp2 6023 5 stack_blocks
start_vpp2 6024 6 insert_tubes
start_vpp2 6025 7 stack_blocks
start_vpp2 6026 7 insert_tubes

echo "waiting for VPP2 to load..."
for i in $(seq 1 40); do
  n=$(ss -tln | grep -cE ":60(2[1-6])")
  echo "listening=$n/6 t=$((i*15))s"
  [ "$n" -ge 6 ] && break
  sleep 15
done
ss -tln | grep -E ":60(2[1-6])"
