#!/bin/bash
# run_pour_scoring.sh — 连续打分 r11(112 fail) -> r12(102 fail)，环境按 wallx-ops run_full.sh
set -u
export HF_HUB_DISABLE_XET=1 HF_ENDPOINT=https://hf-mirror.com HF_HOME=/mnt/public/_flora_scratch/flora_cache
export CUDA_VISIBLE_DEVICES=1
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export CUDA_HOME=/mnt/public/conda/envs/self_forcing
export PATH=$CUDA_HOME/bin:$PATH
export FLASHINFER_CUDA_ARCH_LIST=8.0
export LIBRARY_PATH=$CUDA_HOME/lib:$CUDA_HOME/lib/stubs
export CPATH=$CUDA_HOME/targets/x86_64-linux/include:$CUDA_HOME/include
cd /root/flora_work/Flora || exit 1
MODEL_DIR=$(ls -d /mnt/public/_flora_scratch/flora_cache/hub/models--nvidia--Flora-Rewarder/snapshots/* | head -1)
for b in r11_pour r12_pour; do
  echo "===== START $b $(date '+%F %T') =====" >> /root/flora_work/score_pour_r11r12.log
  /root/flora_work/flora-venv/bin/python -m rewarder.batch_utils.dense_reward \
    --model "$MODEL_DIR" \
    --jobs "/root/flora_work/jobs_${b}_fail.jsonl" \
    --output "/root/flora_work/el_bias_${b}_fail.jsonl" \
    --gpu-memory-utilization 0.72 --max-model-len 16384 --frame-scores --overwrite \
    >> "/root/flora_work/score_${b}.log" 2>&1
  rc=$?
  echo "===== END $b rc=$rc $(date '+%F %T') out_lines=$(wc -l < /root/flora_work/el_bias_${b}_fail.jsonl 2>/dev/null) =====" >> /root/flora_work/score_pour_r11r12.log
done
echo "ALL_DONE $(date '+%F %T')" >> /root/flora_work/score_pour_r11r12.log
