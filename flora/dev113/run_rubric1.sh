#!/bin/bash
export HF_HUB_DISABLE_XET=1 HF_ENDPOINT=https://hf-mirror.com HF_HOME=/mnt/public/_flora_scratch/flora_cache
export CUDA_VISIBLE_DEVICES=$1
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export CUDA_HOME=/mnt/public/conda/envs/self_forcing
export PATH=$CUDA_HOME/bin:$PATH
export FLASHINFER_CUDA_ARCH_LIST=8.0
export LIBRARY_PATH=$CUDA_HOME/lib:$CUDA_HOME/lib/stubs
export CPATH=$CUDA_HOME/targets/x86_64-linux/include:$CUDA_HOME/include
cd /root/flora_work/Flora
MODEL_DIR=$(ls -d /mnt/public/_flora_scratch/flora_cache/hub/models--nvidia--Flora-Rewarder/snapshots/* | head -1)
exec /root/flora_work/flora-venv/bin/python -m rewarder.batch_utils.rubric_reward \
  --model "$MODEL_DIR" --jobs /root/flora_work/$2 --output /root/flora_work/$3 \
  --tensor-parallel-size 1 --gpu-memory-utilization ${4:-0.62} --max-model-len 16384 --overwrite
