#!/bin/bash
set -u
cd /root/flora_work
echo "[chain] start $(date '+%F %T')" >> chain_putb_node1.log
while ! grep -q "===== END" score_putb_gpu2.log 2>/dev/null; do sleep 60; done
echo "[chain] gpu2 r7 done $(date '+%F %T')" >> chain_putb_node1.log
bash run_putb_node1.sh
echo "[chain] node1 done $(date '+%F %T')" >> chain_putb_node1.log
