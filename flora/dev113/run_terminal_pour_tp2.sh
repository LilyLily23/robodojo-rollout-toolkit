#!/bin/bash
export HF_HUB_DISABLE_XET=1 HF_ENDPOINT=https://hf-mirror.com HF_HOME=/mnt/public/_flora_scratch/flora_cache
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export CUDA_HOME=/mnt/public/conda/envs/self_forcing
export PATH=$CUDA_HOME/bin:$PATH
export FLASHINFER_CUDA_ARCH_LIST=8.0
export LIBRARY_PATH=$CUDA_HOME/lib:$CUDA_HOME/lib/stubs
export CPATH=$CUDA_HOME/targets/x86_64-linux/include:$CUDA_HOME/include
export CUDA_VISIBLE_DEVICES=2,3
cd /root/flora_work/Flora
MODEL_DIR=$(ls -d /mnt/public/_flora_scratch/flora_cache/hub/models--nvidia--Flora-Rewarder/snapshots/* | head -1)
exec /root/flora_work/flora-venv/bin/python -m rewarder.batch_utils.terminal_reward \
  --model "$MODEL_DIR" --jobs /root/flora_work/pour_term_jobs.jsonl \
  --output /root/flora_work/pour_term_out.jsonl --with-rationale \
  --tensor-parallel-size 2 --max-num-seqs 2 \
  --gpu-memory-utilization 0.39 --max-model-len 16384 --overwrite
