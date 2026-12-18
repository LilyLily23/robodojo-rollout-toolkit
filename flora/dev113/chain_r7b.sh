#!/bin/bash
while pgrep -f "dense_reward --model .*jobs_elb_r7a.jsonl" >/dev/null; do sleep 3; done
sleep 2
cd /root/flora_work
echo "chain_r7b: launched $(date +%H:%M:%S)" >> logs/chain.log
bash run_full.sh 1 jobs_elb_r7b.jsonl dense_elb_r7b.jsonl 0.72 > logs/elb_r7b.log 2>&1
echo "chain_r7b: finished $(date +%H:%M:%S)" >> logs/chain.log
