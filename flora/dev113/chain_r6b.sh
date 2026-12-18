#!/bin/bash
# wait for r6a to finish, then immediately run r6b on the same GPU (keeps the window)
while pgrep -f "dense_reward --model .*jobs_elb_r6a.jsonl" >/dev/null; do sleep 3; done
sleep 3
cd /root/flora_work
echo "chain_r6b: launched at $(date +%H:%M:%S)" >> logs/chain.log
bash run_full.sh 1 jobs_elb_r6b.jsonl dense_elb_r6b.jsonl 0.72 > logs/elb_r6b.log 2>&1
echo "chain_r6b: finished at $(date +%H:%M:%S)" >> logs/chain.log
