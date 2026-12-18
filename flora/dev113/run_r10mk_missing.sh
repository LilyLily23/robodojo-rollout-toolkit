#!/bin/bash
# run_r10mk_missing.sh — FLORA 打分 r10 mk 缺失 63 eps（gpu2；先关 6041 腾卡）
set -u
export HF_HUB_DISABLE_XET=1 HF_ENDPOINT=https://hf-mirror.com HF_HOME=/mnt/public/_flora_scratch/flora_cache
export CUDA_VISIBLE_DEVICES=2
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export CUDA_HOME=/mnt/public/conda/envs/self_forcing
export PATH=$CUDA_HOME/bin:$PATH
export FLASHINFER_CUDA_ARCH_LIST=8.0
export LIBRARY_PATH=$CUDA_HOME/lib:$CUDA_HOME/lib/stubs
export CPATH=$CUDA_HOME/targets/x86_64-linux/include:$CUDA_HOME/include
cd /root/flora_work/Flora || exit 1
MODEL_DIR=$(ls -d /mnt/public/_flora_scratch/flora_cache/hub/models--nvidia--Flora-Rewarder/snapshots/* | head -1)
echo "===== START $(date '+%F %T') =====" >> /root/flora_work/score_r10mk_missing.log
/root/flora_work/flora-venv/bin/python -m rewarder.batch_utils.dense_reward \
  --model "$MODEL_DIR" \
  --jobs /root/flora_work/jobs_r10_mk_missing.jsonl \
  --output /root/flora_work/el_bias_r10_mk_missing.jsonl \
  --gpu-memory-utilization 0.72 --max-model-len 16384 --frame-scores --overwrite \
  >> /root/flora_work/score_r10mk_missing.log 2>&1
echo "===== END rc=$? $(date '+%F %T') out_lines=$(wc -l < /root/flora_work/el_bias_r10_mk_missing.jsonl 2>/dev/null) =====" >> /root/flora_work/score_r10mk_missing.log
