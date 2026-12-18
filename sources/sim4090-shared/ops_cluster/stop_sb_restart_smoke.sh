#!/bin/bash
# Stop node2 sb workers (free GPU3/GPU4 mem for R2SI), restart smoke with NEW client.
set -uo pipefail
OPS=/mnt/public/hhx/Sim/ops_cluster
L=/opt/rd_home/logs
{
echo "=== stop sb workers + restart smoke $(date +%F_%T) ==="
killtree(){ local p=$1; local k; for k in $(ps -eo pid,ppid | awk -v p="$p" '$2==p{print $1}'); do killtree "$k"; done; kill -TERM "$p" 2>/dev/null; }
# sb45 (g3 stack_blocks 7211), sb67 (g4 stack_blocks 7214)
for pat in "cluster_worker.sh 3 stack_blocks 7211" "cluster_worker.sh 4 stack_blocks 7214"; do
  for pid in $(ps -eo pid,args | awk -v p="$pat" 'index($0,p) && $0 !~ /awk/ {print $1}'); do echo "kill $pat root=$pid"; killtree "$pid"; done
done
sleep 4
# force leftovers by HOME marker
for home in w_g3_p7211 w_g4_p7214; do
  for pid in $(ps -eo pid,args | grep "$home" | grep -v grep | awk '{print $1}'); do kill -9 "$pid" 2>/dev/null; done
done
sleep 2
echo "sb left(w_g3_p7211)=$(ps -eo args | grep -c "w_g3_p7211") sb left(w_g4_p7214)=$(ps -eo args | grep -c "w_g4_p7214")"
echo "tk workers now=$(ps -eo args | grep "bash /mnt/public/hhx/Sim/ops/cluster_worker.sh" | grep -v grep | wc -l)"
# kill old smoke (old client)
for pid in $(ps -eo pid,args | awk 'index($0,"takeover_rollout.py --task stack_bowls_random") && $0 !~ /awk/ {print $1}'); do echo "kill old smoke root=$pid"; killtree "$pid"; done
sleep 3
for pid in $(ps -eo pid,args | awk 'index($0,"takeover_rollout.py --task stack_bowls_random") && $0 !~ /awk/ {print $1}'); do kill -9 "$pid" 2>/dev/null; done
sleep 2
echo "old smoke left=$(ps -eo args | grep -c "[t]akeover_rollout.py --task stack_bowls_random")"
# new tunnels 7221->6013, 7222->6014 (may be 000 until A100 up)
for spec in "7221 6013" "7222 6014"; do
  set -- $spec; lp=$1; rp=$2
  code=$(curl -s -m 3 -o /dev/null -w "%{http_code}" "http://127.0.0.1:${lp}/")
  if [ "$code" != "426" ]; then
    setsid nohup ssh -N -p 41275 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes -o StrictHostKeyChecking=no -L "${lp}:localhost:${rp}" root@113.56.214.18 >> "$L/tunnel_${lp}.log" 2>&1 < /dev/null &
    sleep 2
  fi
  echo "tunnel ${lp}->${rp} = $(curl -s -m 3 -o /dev/null -w "%{http_code}" http://127.0.0.1:${lp}/)"
done
# restart smoke with new client
setsid nohup bash "$OPS/smoke_bowls.sh" > "$L/smoke_bowls.log" 2>&1 < /dev/null &
sleep 8
echo "new smoke procs=$(ps -eo pid,args | grep "[s]moke_bowls.sh" | wc -l)"
echo "=== GPU after sb stop ==="; nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader
} 2>&1 | tee -a "$L/stop_sb_restart_smoke.log"
