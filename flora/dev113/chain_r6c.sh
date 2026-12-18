#!/bin/bash
# wait for r6b to finish, then run r6c on the same GPU
while pgrep -f "dense_reward --model .*jobs_elb_r6b.jsonl" >/dev/null; do sleep 3; done
sleep 3
cd /root/flora_work
echo "chain_r6c: launched $(date +%H:%M:%S)" >> logs/chain.log
bash run_full.sh 1 jobs_elb_r6c.jsonl dense_elb_r6c.jsonl 0.72 > logs/elb_r6c.log 2>&1
echo "chain_r6c: finished $(date +%H:%M:%S)" >> logs/chain.log
