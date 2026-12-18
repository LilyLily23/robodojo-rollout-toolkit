#!/bin/bash
# sb -> it conversion (Lead-approved): when A/G finish their sb slots, convert them to
# insert_tubes workers on spare it tunnels, and re-partition H/F so all 8 it slots are disjoint.
set -uo pipefail
ROOT=/mnt/public/hhx/Sim
LOG=/opt/rd_home/logs/filter_ops_node1.log
TABLE=/opt/rd_home/worker_table.tsv
mkdir -p /opt/rd_home/logs
sb_pending(){ (cd "$ROOT" && python3 cell_queue.py --task stack_blocks --data-roots "$ROOT" --out-root "$ROOT" --slots "$1" --slot-n 8 2>/dev/null | wc -l); }
kill_worker(){ local gpu=$1 task=$2 port=$3
  for p in $(pgrep -f "cluster_worker.sh ${gpu} ${task} ${port} " 2>/dev/null); do PG=$(ps -o pgid= -p "$p" 2>/dev/null|tr -d ' '); [ -n "$PG" ] && kill -9 -"$PG" 2>/dev/null; done
  sleep 2
  for p in $(ps -eo pid,args | awk '/[t]akeover_rollout.py/ {print $1}'); do tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q -- "--server ${port} " && kill -9 "$p" 2>/dev/null; done
  sleep 1
}
launch(){ local gpu=$1 task=$2 port=$3 slots=$4 log=$5
  setsid nohup bash "$ROOT/ops_cluster/w_tk_node1.sh" "$gpu" "$task" "$port" "$slots" 8 > "/opt/rd_home/logs/$log" 2>&1 < /dev/null &
  sleep 2
}
set_row(){ local tag=$1 gpu=$2 task=$3 port=$4 slots=$5 log=$6
  sed -i "s#^${tag}\t.*#${tag}\t${gpu}\t${task}\t${port}\t${slots}\t${log}#" "$TABLE"
}
convert_A(){
  local port=7203
  local best=0 bests=-1
  for s in 0 1 2 3 4 5 6 7; do
    n=$(cd "$ROOT" && python3 cell_queue.py --task insert_tubes --data-roots "$ROOT" --out-root "$ROOT" --slots "$s" --slot-n 8 2>/dev/null | wc -l)
    if [ "$n" -gt "$bests" ]; then bests=$n; best=$s; fi
  done
  echo "$(date +%H:%M:%S) CONVERT A sb->it port=$port slots=$best (heaviest remaining, pending=$bests)" >> "$LOG"
  kill_worker 1 stack_blocks 7219
  launch 1 insert_tubes "$port" "$best" wA_gpu1_7203_it.log
  set_row A 1 insert_tubes "$port" "$best" wA_gpu1_7203_it.log
  date '+%Y-%m-%d %H:%M:%S' > /opt/rd_home/conv_A
  echo "$(date +%H:%M:%S) CONVERTED A -> it worker slot=$best" >> "$LOG"
}
while true; do
  # A: sb slots 0 -> it 7203 slot2 ; H: (1,2)->1, keep port 7212
  if [ ! -f /opt/rd_home/conv_A ] && [ "$(sb_pending 0)" -eq 0 ]; then convert_A; fi
  # G: sb slots 1-7 -> it 7214 slot4 ; F: (7,4)->7, keep port 7210
  if [ ! -f /opt/rd_home/conv_G ] && [ "$(sb_pending '1,2,3,4,5,6,7')" -eq 0 ]; then
    convert G 4 "1,2,3,4,5,6,7" 7214 4 wG_gpu4_7214_it.log F 0 7210 7210 "7" wF_gpu0_7210.log
  fi
  sleep 120
done
