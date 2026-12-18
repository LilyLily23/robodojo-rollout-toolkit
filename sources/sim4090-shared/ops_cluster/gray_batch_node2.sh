#!/bin/bash
# node2 batch-mode grayscale helpers (Lead 2026-10-29 09:52 plan).
#   gray_batch_node2.sh watchdog        start unified hang watchdog (idempotent)
#   gray_batch_node2.sh pause           stop auto_sweep daemon (idempotent)
#   gray_batch_node2.sh resume          start auto_sweep daemon (idempotent)
#   gray_batch_node2.sh batch <tag>     restart ONE worker with RD_BATCH=4 (batch mode)
#   gray_batch_node2.sh rollback <tag>  restart ONE worker with RD_BATCH=1 (single-cell mode)
#   gray_batch_node2.sh status          tags + pending + RD_BATCH of live workers
set -uo pipefail
ROOT=/mnt/public/hhx/Sim
OPS=$ROOT/ops_cluster
W=$OPS/w_tk_node2.sh
LOG=/opt/rd_home/logs/gray_batch_node2.log
mkdir -p /opt/rd_home/logs
TAGS=(sb45 sb67 it4 it6 it57 it4b)
GPUS=(3 4 6 5 7 4)
TASKS=(stack_blocks stack_blocks insert_tubes insert_tubes insert_tubes insert_tubes)
PORTS=(7211 7214 7212 7212 7213 7215)
SLOTS=("4,5" "6,7" "4" "6" "5,7" "0,1,2,3,4,5,6,7")
idx(){ local i; for i in "${!TAGS[@]}"; do [ "${TAGS[$i]}" = "$1" ] && { echo "$i"; return 0; }; done; return 1; }
pending(){ (cd "$ROOT" && python3 cell_queue.py --task "$1" --data-roots "$ROOT" --out-root "$ROOT" \
  --slots "$2" --slot-n 8 --t-order "0 0.15 0.3 0.5 0.7 0.9" --cell-order spread 2>/dev/null | wc -l); }
case "${1:-status}" in
  watchdog) exec bash /mnt/public/hhx/Sim/ops_cluster/start_hang_watchdog_node2.sh ;;
  pause)
    for pid in $(pgrep -f "[/]mnt/public/hhx/Sim/ops_cluster/auto_sweep_node2.sh" 2>/dev/null); do kill "$pid" 2>/dev/null; echo "killed auto_sweep pid=$pid"; done
    echo "[$(date +%H:%M:%S)] auto_sweep paused" >> "$LOG" ;;
  resume)
    if pgrep -f "[/]mnt/public/hhx/Sim/ops_cluster/auto_sweep_node2.sh" >/dev/null; then echo "auto_sweep already running"; else
      setsid nohup bash "$OPS/auto_sweep_node2.sh" > /dev/null 2>&1 < /dev/null &
      sleep 1; echo "auto_sweep started pid=$(pgrep -f '[/]mnt/public/hhx/Sim/ops_cluster/auto_sweep_node2.sh' | tr '\n' ' ')"
      echo "[$(date +%H:%M:%S)] auto_sweep resumed" >> "$LOG"
    fi ;;
  batch|rollback)
    TAG=${2:?usage: gray_batch_node2.sh batch|rollback <tag>}
    i=$(idx "$TAG") || { echo "unknown tag: $TAG (known: ${TAGS[*]})" >&2; exit 2; }
    GPU=${GPUS[$i]}; TASK=${TASKS[$i]}; PORT=${PORTS[$i]}; SL=${SLOTS[$i]}
    RB=4; [ "$1" = "rollback" ] && RB=1
    echo "[$(date +%H:%M:%S)] $1 $TAG gpu=$GPU $TASK:$PORT slots=$SL RD_BATCH=$RB" | tee -a "$LOG"
    for pid in $(ps -eo pid,args | grep "cluster_worker.sh ${GPU} ${TASK} ${PORT} " | grep -v grep | awk '{print $1}'); do
      bash "$OPS/kill_worker_tree.sh" "$pid" "$PORT" | tail -3
    done
    sleep 2
    bash "$OPS/purge_kit_state.sh"
    RD_BATCH=$RB setsid nohup bash "$W" "$GPU" "$TASK" "$PORT" "$SL" 8 \
      > "/opt/rd_home/logs/w_tk_node2_${TAG}_b${RB}.log" 2>&1 < /dev/null &
    sleep 3
    echo "[$(date +%H:%M:%S)] $TAG relaunched RD_BATCH=$RB log=/opt/rd_home/logs/w_tk_node2_${TAG}_b${RB}.log" | tee -a "$LOG" ;;
  status)
    echo "--- live workers / RD_BATCH ---"
    for p in $(ps -eo pid,args | grep "[t]akeover_rollout.py" | awk '{print $1}'); do
      rb=$(tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep "^RD_BATCH=" | head -1)
      cvd=$(tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep "^CUDA_VISIBLE_DEVICES=" | head -1)
      sl=$(tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep "^SLOT_LIST=" | head -1)
      echo "pid=$p $cvd $sl ${rb:-RD_BATCH=<default=4>}"
    done
    echo "--- tags ---"
    for i in "${!TAGS[@]}"; do
      printf "%-5s gpu=%s %s:%s slots=%-15s pending=%s\n" "${TAGS[$i]}" "${GPUS[$i]}" "${TASKS[$i]}" "${PORTS[$i]}" "${SLOTS[$i]}" "$(pending "${TASKS[$i]}" "${SLOTS[$i]}")"
    done
    echo "--- auto_sweep: $(pgrep -f '[/]mnt/public/hhx/Sim/ops_cluster/auto_sweep_node2.sh' | wc -l) proc; hang_watchdog: $(pgrep -f '[h]ang_watchdog_unified.sh' | wc -l) proc ---" ;;
  *) echo "usage: gray_batch_node2.sh {watchdog|pause|resume|batch <tag>|rollback <tag>|status}" >&2; exit 2 ;;
esac
