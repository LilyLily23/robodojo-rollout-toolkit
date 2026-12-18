#!/bin/bash
# When a node2 sb worker's own-slots stack_blocks pending hits 0, restart it as insert_tubes (main grid it tail).
set -uo pipefail
G=/mnt/public/hhx/Sim
OPS=$G/ops_cluster
L=/opt/rd_home/logs
LOG=$L/sb_to_it.log
mkdir -p "$L"
echo "=== sb_to_it start $(date +%F_%T) ===" >> "$LOG"
pend(){ (cd "$G" && python3 cell_queue.py --task stack_blocks --data-roots "$G" --out-root "$G" --slots "$1" --slot-n 8 --t-order "0 0.15 0.3 0.5 0.7 0.9" --cell-order spread 2>/dev/null | wc -l); }
kill_tree(){ local r=$1 c; for c in $(ps -eo pid,ppid | awk -v r="$r" '$2==r{print $1}'); do kill_tree "$c"; done; kill -9 "$r" 2>/dev/null; }
convert(){ # name gpu oldport slots newport newtask newslots
  local name=$1 gpu=$2 oldport=$3 slots=$4 newport=$5 newslots=$6
  [ -f "/opt/rd_home/conv_grid_${name}" ] && return 0
  local p; p=$(pend "$slots"); [ "${p:-0}" -ne 0 ] && return 0
  echo "[$(date +%H:%M:%S)] CONVERT $name sb->it: sb pending slots=$slots is 0" >> "$LOG"
  for pid in $(ps -eo pid,args | grep -F "cluster_worker.sh" | grep -F "stack_blocks $oldport $slots" | grep -v grep | awk '{print $1}'); do kill_tree "$pid"; done
  sleep 4
  setsid nohup env RD_BATCH=4 RD_OBS_SHRINK=2 bash "$OPS/w_tk_node2.sh" "$gpu" insert_tubes "$newport" "$newslots" 8 > "$L/w_tk_conv_${name}_g${gpu}_p${newport}.log" 2>&1 < /dev/null &
  date '+%F %T' > "/opt/rd_home/conv_grid_${name}"
  echo "[$(date +%H:%M:%S)] CONVERT $name relaunched as insert_tubes slots=$newslots port=$newport" >> "$LOG"
}
# tunnel for 6026 (it) if missing
if ! curl -s -m 3 -o /dev/null http://127.0.0.1:7236/ 2>/dev/null; then
  setsid nohup ssh -N -p 41275 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes -o StrictHostKeyChecking=no -L 7236:localhost:6026 root@113.56.214.18 >> "$L/tunnel_7236.log" 2>&1 < /dev/null &
  sleep 2
fi
echo "[$(date +%H:%M:%S)] tunnel 7236 (6026) = $(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:7236/)" >> "$LOG"
while true; do
  convert sb45 4 7232 "4,5" 7236 "4,6"
  convert sb67 5 7230 "6,7" 7231 "5,7"
  sleep 120
done
