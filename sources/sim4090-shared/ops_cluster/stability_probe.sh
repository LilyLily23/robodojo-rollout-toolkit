#!/bin/bash
# 30s-cadence stability/throughput evidence for node1 workers (node-local, append-only).
LOG=/opt/rd_home/logs/stability.log
K=/mnt/public/cwy/robodojo-x1pro/env/lib/python3.11/site-packages/isaacsim/kit/data/Kit/Isaac-Sim/5.1
TKO=/mnt/public/hhx/Sim/takeover
START_REF=${START_REF:-/opt/rd_home/stability_start}
[ -f "$START_REF" ] || date '+%Y-%m-%d %H:%M:%S' > "$START_REF"
mkdir -p /opt/rd_home/logs
while true; do
  TS=$(date '+%m-%d %H:%M:%S')
  NW=$(pgrep -fc "cluster_worker.sh" 2>/dev/null || true); NW=${NW:-0}
  NI=$(pgrep -fc "takeover_rollout.py --task" 2>/dev/null || true); NI=${NI:-0}
  ENVOK=$(grep -ah "env built in" /opt/rd_cell_logs/*.log 2>/dev/null | wc -l)
  FATAL=$(grep -ahE "Fatal Python error|dumped core" /opt/rd_cell_logs/*.log 2>/dev/null | wc -l)
  BEST_NEW=$(find "$TKO" -name best_of_3.json -newer "$START_REF" 2>/dev/null | wc -l)
  ATT_NEW=$(find "$TKO" -name 'attempt*_episode.json' -newer "$START_REF" 2>/dev/null | wc -l)
  NEWEST=$(find "$TKO" -type f \( -name best_of_3.json -o -name 'attempt*_episode.json' \) -printf '%TH:%TM %p\n' 2>/dev/null | sort | tail -1)
  CRASH=$(find "$K" -maxdepth 1 -name 'crash_*.txt' 2>/dev/null | wc -l)
  T1=$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:7201/ 2>/dev/null)
  T2=$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:7202/ 2>/dev/null)
  LOAD=$(cut -d' ' -f1 /proc/loadavg)
  echo "$TS workers=$NW isaac=$NI env_built=$ENVOK fatal_lines=$FATAL best_new=$BEST_NEW att_new=$ATT_NEW crashfiles=$CRASH tun7201=$T1 tun7202=$T2 load=$LOAD newest=[$NEWEST]" >> "$LOG"
  sleep 30
done
