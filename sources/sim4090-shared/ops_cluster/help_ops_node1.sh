#!/bin/bash
# Endgame helper: when a worker's own slot empties, move it to help the heaviest remaining slot.
# G (slots 4) -> slot 3 (help D); F (slots 7) -> slot 6 (help C); A/H (slot 0) -> heaviest other.
set -uo pipefail
ROOT=/mnt/public/hhx/Sim
LOG=/opt/rd_home/logs/help_ops_node1.log
mkdir -p /opt/rd_home/logs
pend(){ (cd "$ROOT" && python3 cell_queue.py --task insert_tubes --data-roots "$ROOT" --out-root "$ROOT" --slots "$1" --slot-n 8 2>/dev/null | wc -l); }
heaviest(){ local best=0 bests=-1
  for s in 0 1 2 3 4 5 6 7; do n=$(pend "$s"); [ "$n" -gt "$bests" ] && { bests=$n; best=$s; }; done
  echo "$best $bests"
}
killw(){ local gpu=$1 port=$2
  for p in $(pgrep -f "cluster_worker.sh ${gpu} insert_tubes ${port}" 2>/dev/null); do PG=$(ps -o pgid= -p "$p" 2>/dev/null|tr -d ' '); [ -n "$PG" ] && kill -9 -"$PG" 2>/dev/null; done
  sleep 2
  for p in $(ps -eo pid,args | awk '/[t]akeover_rollout.py/ {print $1}'); do tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q -- "--server ${port} " && kill -9 "$p" 2>/dev/null; done
  sleep 1
  for p in $(ps -eo pid,ppid,args | awk '/[r]un_tcurve.sh/ && $2==1 {print $1}'); do kill -9 "$p" 2>/dev/null; done
}
relaunch(){ local tag=$1 gpu=$2 port=$3 slots=$4 log=$5
  killw "$gpu" "$port"
  setsid nohup bash "$ROOT/ops_cluster/w_tk_node1.sh" "$gpu" insert_tubes "$port" "$slots" 8 > "/opt/rd_home/logs/$log" 2>&1 < /dev/null &
  sleep 2
  sed -i "s/^${tag}\t.*/${tag}\t${gpu}\tinsert_tubes\t${port}\t${slots}\t${log}/" /opt/rd_home/worker_table.tsv
  date '+%Y-%m-%d %H:%M:%S' > "/opt/rd_home/help_${tag}"
  echo "$(date +%H:%M:%S) HELP $tag -> slots $slots (own slot empty)" >> "$LOG"
}
while true; do
  # G: slot 4 empty -> help heaviest among {3,6,0,5,7}
  if [ ! -f /opt/rd_home/help_G ] && [ "$(pend 4)" -eq 0 ]; then
    read hs hn <<< "$(heaviest)"; relaunch G 4 7214 "$hs" wG_gpu4_7214_it.log
  fi
  # F: slot 7 empty -> help heaviest among {3,6,0,5,4}
  if [ ! -f /opt/rd_home/help_F ] && [ "$(pend 7)" -eq 0 ]; then
    read hs hn <<< "$(heaviest)"; relaunch F 0 7210 "$hs" wF_gpu0_7210.log
  fi
  sleep 120
done
