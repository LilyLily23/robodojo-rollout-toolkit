#!/bin/bash
# Wait for a free A100, then run terminal_reward on the pour sample.
OUT=/root/flora_work/pour_term_out.jsonl
LOG=/root/flora_work/logs/terminal_pour_watcher.log
NEED=62500   # MiB free needed for util 0.72 (58982) + margin
for i in $(seq 1 90); do
  BEST=$(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits | \
         awk -F", " -v need=$NEED "{free=\$3-\$2; if (free>need) {print \$1\" \"free}}" | sort -k2 -rn | head -1)
  if [ -n "$BEST" ]; then
    GPU=$(echo $BEST | cut -d" " -f1); FREE=$(echo $BEST | cut -d" " -f2)
    echo "$(date +%H:%M:%S) found GPU $GPU free ${FREE}MiB -> launching" >> $LOG
    sed "s/^export CUDA_VISIBLE_DEVICES=.*/export CUDA_VISIBLE_DEVICES=$GPU/" /root/flora_work/run_terminal_pour.sh \
      | sed "s/--gpu-memory-utilization 0.55/--gpu-memory-utilization 0.72/" > /tmp/run_term_gpu.sh
    chmod +x /tmp/run_term_gpu.sh
    /tmp/run_term_gpu.sh >> /root/flora_work/logs/terminal_pour_final.log 2>&1
    if [ -s "$OUT" ]; then echo "$(date +%H:%M:%S) DONE $(wc -l < $OUT) records" >> $LOG; exit 0; fi
    echo "$(date +%H:%M:%S) attempt on GPU $GPU failed" >> $LOG
  fi
  sleep 40
done
echo "$(date +%H:%M:%S) GAVE UP no free GPU" >> $LOG
