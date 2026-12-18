#!/bin/bash
set -x
export HF_HUB_DISABLE_XET=1 HF_ENDPOINT=https://hf-mirror.com HF_HOME=/mnt/public/_flora_scratch/flora_cache
export CUDA_VISIBLE_DEVICES=${CVD:-4}
export TOKENIZERS_PARALLELISM=false
cd /root/flora_work/Flora
MODEL_DIR=$(ls -d /mnt/public/_flora_scratch/flora_cache/hub/models--nvidia--Flora-Rewarder/snapshots/* | head -1)
echo "MODEL_DIR=$MODEL_DIR"
date +%H:%M:%S
/root/flora_work/flora-venv/bin/python -m rewarder.batch_utils.dense_reward \
  --model "$MODEL_DIR" \
  --jobs /root/flora_work/videos/jobs.jsonl \
  --output /root/flora_work/dense_smoke.jsonl \
  --gpu-memory-utilization ${UTIL:-0.72} \
  --max-model-len 16384 \
  --frame-scores \
  --overwrite
echo "EXIT=$?"
date +%H:%M:%S
