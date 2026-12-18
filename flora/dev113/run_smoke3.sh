#!/bin/bash
set -x
export HF_HUB_DISABLE_XET=1 HF_ENDPOINT=https://hf-mirror.com HF_HOME=/mnt/public/_flora_scratch/flora_cache
export CUDA_VISIBLE_DEVICES=${CVD:-4}
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export CUDA_HOME=/mnt/public/conda/envs/self_forcing
export PATH=$CUDA_HOME/bin:$PATH
export FLASHINFER_CUDA_ARCH_LIST=8.0
export LIBRARY_PATH=$CUDA_HOME/lib:$CUDA_HOME/lib/stubs
export CPATH=$CUDA_HOME/targets/x86_64-linux/include:$CUDA_HOME/include
cd /root/flora_work/Flora
MODEL_DIR=$(ls -d /mnt/public/_flora_scratch/flora_cache/hub/models--nvidia--Flora-Rewarder/snapshots/* | head -1)
date +%H:%M:%S
/root/flora_work/flora-venv/bin/python -m rewarder.batch_utils.dense_reward \
  --model "$MODEL_DIR" \
  --jobs /root/flora_work/videos/jobs2.jsonl \
  --output /root/flora_work/dense_smoke2.jsonl \
  --gpu-memory-utilization ${UTIL:-0.78} \
  --max-model-len 16384 \
  --frame-scores \
  --overwrite
echo "EXIT=$?"
date +%H:%M:%S
